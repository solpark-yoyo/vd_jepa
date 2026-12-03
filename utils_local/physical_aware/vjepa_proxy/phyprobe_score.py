"""PhyProbe 원본 evaluator (Ku et al., NeurIPS 2026; 공개 code github.com/vinesmsuic/PhyProbe, head huggingface.co/vinesmsuic/PhyProbe, MIT) 로 영상 점수 (GPU).

2026-11-29 사용자: PhyProbe evaluator 도 PC 상관 표에 넣자. 공개 package `phyprobe` (variant pecore_paper = 논문 재현, frozen PE-Core-G14-448 + 1M head) 를
고치지 않고 그대로 부름. 전처리 = package 의 load_video 기본값 (16 fps 로 다시 고른 뒤 전체 길이에서 48 frame 균등, 480×480 letterbox, bf16 autocast).
영상 = db100 의 4 초 clip (record/<db>/clips; PC·WMReward 와 같은 구간). 기록은 raw logit (clamp 전; 순위 동점을 줄임) 과 package 의 clamp [0,1] 점수 둘 다.
점수가 클수록 위반이 심함 → proxy 는 −raw (plugins.phyprobe_official).
주의: PhyProbe 학습 data 에 VideoPhy2 가 들어 있어 (논문) VideoPhy PC 와의 상관이 같은 계열 data 로 높게 나올 수 있음.

env: conda env phyprobe (python 3.11; package `phyprobe` + `perception_models` (>= 3.11 필요) — env vd 는 3.10 이라 따로).
가중치는 ckpt/original_ckpt/evaluator/phyprobe/ 에 직접 둠 (head pecore_paper.pt = HF vinesmsuic/PhyProbe, PE-Core-G14-448.pt = HF facebook/PE-Core-G14-448).
이어 하기: <out>/scores.jsonl 에 영상마다 한 줄 (clip sha256 이 같고 유한하면 건너뜀). 여러 GPU: --num_gpus N (영상 k → GPU k % N, shard 조각을 merge).
batch: --batch_size 는 1 만 (bf16 이라 batch 구성에 따라 값이 달라질 수 있음; 여러 GPU 로 나눠 빠르게). 기록마다 모델 지문 (head sha·package 판) 을 남김.

  python -m utils_local.physical_aware.vjepa_proxy.phyprobe_score --list <db100>/record/<db>/list.csv --clips <db100>/record/<db>/clips \
         --out <exp>/record/<db>/phyprobe [--batch_size 1] [--num_gpus 2]
"""
import argparse
import json
import math
import os
import sys
import time

from utils_local.common import multi_gpu as MG
from utils_local.common.shard import add_shard_args, check_shard, part_path, shard_items
from utils_local.physical_aware.vjepa_proxy.extract import check_in_workdir, file_sha, read_list


def read_done(path):
    out = {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(r.get("raw"), (int, float)) and math.isfinite(r["raw"]):
            out[r["video"]] = r
        else:
            out.pop(r.get("video"), None)
    return out


HEAD_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ckpt", "original_ckpt", "evaluator", "phyprobe", "pecore_paper.pt")
PE_LOCAL = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "ckpt", "original_ckpt", "evaluator", "phyprobe", "PE-Core-G14-448.pt")


def use_local_pe():
    """perception_models 가 PE-Core-G14-448 을 HF 에서 받는 대신 ckpt 의 같은 파일 (huggingface.co/facebook/PE-Core-G14-448 의 PE-Core-G14-448.pt) 을 읽게."""
    import core.vision_encoder.config as C
    import core.vision_encoder.pe as P
    p = os.path.realpath(PE_LOCAL)
    if not os.path.isfile(p):
        raise SystemExit(f"[phyprobe] PE-Core 가중치 없음: {p}")
    orig = C.fetch_pe_checkpoint
    def fetch(name, path=None):
        return p if (name == "PE-Core-G14-448" and path is None) else orig(name, path)
    C.fetch_pe_checkpoint = fetch; P.fetch_pe_checkpoint = fetch


def model_fp():
    """head (pecore_paper.pt) sha256 + PE-Core 가중치 지문 (크기·앞뒤 64 MB) + package 판 → 바뀌면 옛 점수를 쓰지 않음 (Codex pp r1·r2)."""
    import phyprobe
    from importlib.metadata import version
    from utils_local.physical_aware.vjepa_proxy.extract import ckpt_fp
    head = os.path.realpath(HEAD_LOCAL)
    return (f"phyprobe {version('phyprobe')} perception_models {version('perception_models')} torch {version('torch')} head {file_sha(head)[:16]} "
            f"pe {ckpt_fp(os.path.realpath(PE_LOCAL))[:40]} bf16 batch1")


def all_done(a, vids, shas, fp):
    """본 파일 + shard 조각 (있는 것 전부) 에서, 지금 목록의 영상마다 같은 clip sha·모델 지문의 기록."""
    import glob
    rec = {}
    base = os.path.join(a.out, "scores.jsonl")
    for p in [base] + sorted(glob.glob(os.path.join(a.out, "scores.s*of*.jsonl"))):
        for v, r in read_done(p).items():
            if v in shas and r.get("clip_sha") == shas[v] and r.get("model_fp") == fp:
                rec[v] = r
    return {v: rec[v] for v in vids if v in rec}


def trim_partial(path):
    """끊겨서 줄바꿈 없이 끝난 마지막 줄을 지움 (이어 쓰는 첫 줄이 깨지지 않게)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if not data.endswith(b"\n"):
            f.truncate(data.rfind(b"\n") + 1)


def run(a, vids, shas):
    import torch
    import phyprobe
    from phyprobe._preprocess import load_video
    from utils_local.common.progress import pbar
    fp = model_fp()
    mine = shard_items(vids, a.shard_id, a.num_shards)
    out = part_path(os.path.join(a.out, "scores.jsonl"), a.shard_id, a.num_shards); trim_partial(out)
    done = all_done(a, mine, shas, fp); left = [v for v in mine if v not in done]
    print(f"[phyprobe] shard {a.shard_id}/{a.num_shards}: {len(mine)} 영상, 남은 {len(left)}", flush=True)
    if not left:
        return 0
    use_local_pe()
    m = phyprobe.PhyProbe(checkpoint=os.path.realpath(HEAD_LOCAL), device=a.device)   # head 도 ckpt 폴더의 파일 (사용자 2026-11-29: ckpt 는 폴더에 직접)
    bar = pbar(total=len(mine), desc=f"phyprobe s{a.shard_id}", unit="video"); bar.update(len(mine) - len(left))
    with open(out, "a", encoding="utf-8") as f:
        for i in range(0, len(left), a.batch_size):
            chunk = left[i:i + a.batch_size]; t0 = time.time()
            x = torch.cat([load_video(os.path.join(a.clips, os.path.basename(v)), num_frames=m._frames, height=m._height, width=m._width, fps=m._fps)
                           for v in chunk]).to(m.device)
            with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
                raw = m._model(x).reshape(len(chunk)).float().cpu().tolist()
            for v, r in zip(chunk, raw):
                if not math.isfinite(r):
                    raise RuntimeError(f"{v}: 유한하지 않은 점수")
                f.write(json.dumps({"video": v, "raw": r, "score": min(1.0, max(0.0, r)), "clip_sha": shas[v], "model_fp": fp,
                                    "frames": m._frames, "fps": m._fps, "hw": [m._height, m._width], "batch": len(chunk),
                                    "sec": round(time.time() - t0, 3)}) + "\n")
            f.flush(); bar.update(len(chunk))
    bar.close()
    return 0


def merge(a, vids, shas):
    done = all_done(a, vids, shas, model_fp())
    miss = [v for v in vids if v not in done]
    if miss:
        print(f"[phyprobe] 빠진 영상 {len(miss)} 개 {miss[:3]}", flush=True); return 3
    p = os.path.join(a.out, "scores.jsonl"); tmp = p + f".tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        for v in vids:
            f.write(json.dumps(done[v]) + "\n")
    os.replace(tmp, p)
    return 0


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True); ap.add_argument("--clips", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--batch_size", type=int, default=1, help="1 만 (bf16 점수가 batch 구성에 따라 달라지지 않게; Codex pp r1)")
    ap.add_argument("--device", default="cuda")
    MG.add_args(ap); add_shard_args(ap)
    a = ap.parse_args(argv)
    if a.batch_size != 1:
        raise SystemExit("[phyprobe] --batch_size 는 1 만 (영상마다 같은 값; 여러 GPU 는 --num_gpus)")
    check_shard(a.shard_id, a.num_shards); check_in_workdir(a.out); os.makedirs(a.out, exist_ok=True)
    vids = read_list(a.list)
    shas = {v: file_sha(os.path.join(a.clips, os.path.basename(v))) for v in vids}
    if a.num_gpus > 1:
        fp = model_fp()
        rc = MG.run_on_gpus("utils_local.physical_aware.vjepa_proxy.phyprobe_score", argv, a.num_gpus, os.path.join(a.out, "log"),
                            done_fn=lambda: len(all_done(a, vids, shas, fp)), total=len(vids), desc=f"phyprobe ×{a.num_gpus}gpu")
        return rc or merge(a, vids, shas)
    rc = run(a, vids, shas)
    return rc or (merge(a, vids, shas) if a.num_shards == 1 else 0)


if __name__ == "__main__":
    sys.exit(main())
