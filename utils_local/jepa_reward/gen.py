"""생성 (B3·B4 의 before/after): prompt × seed 마다 video (mp4) 와 마지막 latent (학습 대상, 정규화된 latent 공간) 를 저장. batch·이어 하기.

  python -m utils_local.jepa_reward.gen --ckpt <Wan2.2-TI2V-5B-Diffusers> --prompts prompts.txt --out <dir> \
      --n_seeds 2 --H 256 --W 448 --T 17 --nfe 20 [--lora lora.safetensors] [--batch_size 2]
출력 (<out>):
  videos/<pid>_s<seed>.mp4   생성 video (fps --fps)
  latents/<pid>_s<seed>.pt   마지막 denoise step 뒤 latent [48, F, H/16, W/16] bf16 (VAE 정규화 공간 = transformer 가 다루는 공간)
  emb/<pid>.pt               prompt_embeds [512, 4096] bf16 (학습의 text 조건; CFG 없는 조건부 항)
  list.csv                   video, prompt_id, seed, prompt (measure --list 로 바로 씀)
--videos_dir <dir> (2026-11-19): mp4 를 <out>/videos 대신 <dir>/v<sha256(prompt 글) 앞 12>_s<seed>.mp4 에 바로 씀 (results/<prompt_name>/; 다른 prompt 수의 실행과 함께 쓰는 폴더). list.csv 의 video 열 = --out 기준 상대 경로,
  latent·emb·list·log 는 <out> 에 그대로. <dir> 에 mp4 가 있으면 끝난 것으로 건너뜀 (latent 없어도; 다른 실행이 만든 영상). 같은 영상을 다른 생성 조건으로 만든 실행이 있으면 멈춤 (common/video_out.py).
  gen_log.csv                id, sec (batch 시간 / batch 크기), peak_vram_mib, batch
같은 명령을 다시 실행하면 mp4·latent 가 모두 있는 항목은 건너뜀. seed = seed0 + k (k = 0..n_seeds−1, prompt 마다 같음 → before/after 가 같은 noise).
prompts: 한 줄 하나 (빈 줄·# 무시) 또는 csv (id, prompt 열). id 가 없으면 p00, p01, … id 는 겹치면 안 되고 경로 문자 (/, .., 공백 등) 가 없어야 함.
이어 하기 조건 (2026-11-17 Codex r1): gen_conf.json (ckpt 지문·LoRA 파일 sha·H·W·T·nfe·guidance·fps·rank·negative prompt) 이 이번 값과
  다르면 멈춤 (옛 영상·latent 를 다른 조건의 결과로 쓰지 않게; 폴더를 옮기거나 지우고 다시). 옛 list.csv 에 같은 video 가 다른 prompt·seed 로
  있으면 멈춤. emb 도 tmp → rename, 읽을 수 없는 emb 는 다시 만듦. latent·frame 이 유한하지 않은 video 는 저장하지 않고 끝에 실패 (exit 1).
--backbone (2026-11-17 B16): wan (기본; 위 그대로, gen_conf 도 옛 판과 같음) | cogvideox = VideoREPA 공식 inference (inference/generate.py) 설정:
  pipeline·LoRA fuse (scale = lora_alpha/rank)·DPM trailing·VAE slicing/tiling = physbench/vrepa_gen.build_pipe 그대로 (lora_train/cogvideox.load_pipeline),
  기본 480×720×49, 50 step, guidance 6 (use_dynamic_cfg), fps 8, negative prompt 없음, prompt = 주어진 줄 그대로 (긴 prompt 변환 없음).
  --lora = <폴더>/pytorch_lora_weights.safetensors (train.py --backbone cogvideox 출력 또는 공개 VideoREPA_5B), rank·alpha 는 옆 .json 또는
  --rank·--lora_alpha. latent 는 [16, F, H/8, W/8] (VAE scaling 된 공간), emb [226, 4096]. VideoPhy 평가용 영상은 physbench/vrepa_gen 을 씀.
여러 GPU (2026-11-27): --shard_id/--num_shards (기본 env SHARD_ID/NUM_SHARDS; shells/offline/common/multi_gpu.sh run_sharded) 이면 (prompt × seed)
  목록의 자리 k 를 shard k % n 이 생성 (같은 --out·--videos_dir 를 함께 씀; seed 는 항목마다 고정이라 shard·batch 와 무관). 함께 쓰는 파일
  (gen_conf·list·prompt_log·emb) 은 process 마다 다른 tmp → rename, gen_log 는 shard 마다 gen_log.s<i>of<n>.csv. 끝난 뒤 확인:
  python -m utils_local.common.shard check_files --list <out>/list.csv --root <out> (영상 전부 있는지). 진행 = tqdm (stderr).
batch 크기 (2026-11-27 측정, utils_local/check/gen_batch_probe.py): --batch_size 가 다르면 같은 seed 라도 영상이 다름 (batch 경로 버그는 아님:
  같은 run 두 번·batch 안 두 칸은 똑같음). bf16 text encoder (batch 모양에 따라 embedding 상대 3%) 와 transformer (한 step 0.7%) 의
  kernel 수치 차이가 CFG (×5) 와 20 step 에서 커져 최종 latent rel L2 0.3 정도. → 비교할 영상은 같은 --batch_size 로 만들 것 (기본 1).
  GPU N 장은 batch 를 통째로 worker 에 나눠 (shard.shard_items block = batch) 같은 batch 면 N 과 무관하게 같은 영상."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import sys
import time

import torch

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.common import video_out as VO
from utils_local.jepa_reward import wan


SAFE_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")


def check_ids(ids, what="prompt id"):
    """id 가 파일 이름으로 안전한지 (경로 문자·.. 없음) 와 겹치지 않는지. 아니면 멈춤."""
    bad = [x for x in ids if not SAFE_ID.match(str(x)) or ".." in str(x)]
    if bad:
        raise SystemExit(f"[gen] 파일 이름으로 쓸 수 없는 {what}: {bad[:5]} (영문·숫자·_ . - 만, 경로 문자 없이)")
    seen, dup = set(), []
    for x in ids:
        (dup.append(x) if x in seen else seen.add(x))
    if dup:
        raise SystemExit(f"[gen] {what} 가 겹침: {sorted(set(dup))[:5]} (video·latent·emb 를 덮어쓰게 됨)")


def read_prompts(path):
    if path.endswith(".csv"):
        rows = list(csv.DictReader(open(path)))
        out = [(r.get("id") or f"p{i:02d}", r["prompt"]) for i, r in enumerate(rows)]
    else:
        lines = [l.strip() for l in open(path) if l.strip() and not l.strip().startswith("#")]
        out = [(f"p{i:02d}", l) for i, l in enumerate(lines)]
    check_ids([pid for pid, _ in out])
    return out


def sha_file(path):
    if not path:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


def gen_conf(a):
    """이 폴더의 영상을 만드는 조건 (batch_size·cpu_offload 는 뺌). 이어 하기 때 같아야 함."""
    if getattr(a, "backbone", "wan") == "cogvideox":
        return cog_gen_conf(a)
    c = {"ckpt_fp": wan.ckpt_fp(a.ckpt, ["transformer", "vae", "text_encoder", "tokenizer", "scheduler"]),
         "lora_sha": sha_file(a.lora) if a.lora else None, "rank": a.rank if a.lora else None,
         "H": a.H, "W": a.W, "T": a.T, "nfe": a.nfe, "guidance": a.guidance, "fps": a.fps,
         "negative_sha": hashlib.sha256(wan.NEG.encode()).hexdigest()[:16], "max_sequence_length": 512}
    return dict(c, backbone="wan21") if getattr(a, "backbone", "wan") == "wan21" else c     # Wan2.2 조건은 옛 판과 같게


def cog_gen_conf(a):
    from utils_local.physbench import vrepa_gen as VG
    return {"backbone": "cogvideox", "ckpt_fp": VG.ckpt_fp(a.ckpt), "lora_sha": sha_file(a.lora) if a.lora else None,
            "rank": a.rank if a.lora else None, "lora_alpha": a.lora_alpha if a.lora else None,
            "H": a.H, "W": a.W, "T": a.T, "nfe": a.nfe, "guidance": a.guidance, "use_dynamic_cfg": True, "fps": a.fps,
            "scheduler": "CogVideoXDPMScheduler(trailing)", "negative": None, "max_sequence_length": 226, "dtype": "bfloat16",
            "pipeline": "physbench.vrepa_gen.build_pipe", "pipe_code_sha": sha_file(os.path.join(VG.OFFICIAL, "models", "cogvideox_align.py"))}


def check_list(path, todo_all):
    """옛 list.csv 의 같은 video 가 다른 prompt·seed 면, 또는 같은 prompt_id 가 (seed 와 상관없이) 다른 prompt 면 멈춤
    (같은 이름의 옛 영상·emb 를 다른 prompt 의 결과로 쓰지 않게)."""
    if not os.path.exists(path):
        return
    rows = list(csv.DictReader(open(path)))
    oldp = {}
    for r in rows:
        oldp.setdefault(r["prompt_id"], r.get("prompt"))
    badp = sorted({pid for pid, p, s, vid in todo_all if oldp.get(pid) is not None and oldp[pid] != p})
    if badp:
        raise SystemExit(f"[gen] {path} 의 prompt_id {badp[:3]} 가 다른 prompt 로 만들어졌음 (emb·영상) → 다른 --out 을 쓰거나 옛 결과를 옮긴 뒤 다시")
    old = {os.path.basename(r["video"]): r for r in rows}                      # 파일 이름으로 비교 (--videos_dir 이면 video 열이 상대 경로)
    bad = [vid for pid, p, s, vid in todo_all
           if f"{vid}.mp4" in old and (old[f"{vid}.mp4"]["prompt_id"], str(old[f"{vid}.mp4"]["seed"]),
                                       old[f"{vid}.mp4"].get("prompt", p)) != (pid, str(s), p)]
    if bad:
        raise SystemExit(f"[gen] {path} 의 video {bad[:3]} 가 다른 prompt·seed 로 만들어졌음 → 다른 --out 을 쓰거나 옛 결과를 옮긴 뒤 다시")


def check_prompt_log(path, prompts):
    """prompt_id → prompt sha256 을 실행이 바뀌어도 (--limit_prompts 로 목록이 줄어도) 계속 쌓아 둠. 같은 id 가 다른 prompt 면 멈춤
    (list.csv 는 이번 목록만 적어서 빠진 id 의 옛 prompt 를 잊음; Codex r1, 2026-11-17)."""
    log = json.load(open(path)) if os.path.exists(path) else {}
    cur = {pid: hashlib.sha256(p.encode()).hexdigest()[:16] for pid, p in prompts}
    bad = sorted(pid for pid, h in cur.items() if log.get(pid) not in (None, h))
    if bad:
        raise SystemExit(f"[gen] {path}: prompt_id {bad[:3]} 가 예전에 다른 prompt 로 쓰였음 → 다른 --out 을 쓰거나 옛 결과를 옮긴 뒤 다시")
    log.update(cur)
    tmp = f"{path}.tmp.{os.getpid()}"   # shard 가 함께 씀: tmp 이름이 겹치지 않게
    with open(tmp, "w") as f:
        json.dump(log, f, indent=1, sort_keys=True)
    os.replace(tmp, path)


def merge_gen_logs(out):
    """worker 의 gen_log.s<i>of<n>.csv → gen_log.csv 에 덧붙이고 조각을 지움 (N = 1 과 같은 파일 이름)."""
    main_p = os.path.join(out, "gen_log.csv"); parts = SH.part_paths(main_p)
    if not parts:
        return
    head = ["id", "sec", "peak_vram_mib", "batch", "lora"]
    def read(q):                                                      # 개행으로 끝난 줄만 (끊긴 마지막 줄은 버림)
        if not os.path.exists(q):
            return []
        txt = open(q, newline="").read()
        if txt and not txt.endswith("\n"):
            txt = txt[:txt.rfind("\n") + 1]
        return list(csv.reader(txt.splitlines()))[1:]
    ok = lambda r: len(r) == len(head) and r[0]                       # 끊긴 줄 (열 수가 다름) 은 버림
    base = [r for r in read(main_p) if ok(r)]
    seen = {r[0] for r in base}
    add = []
    for q in parts:
        for r in read(q):
            if ok(r) and r[0] not in seen:                            # 합치다 끊겨 다시 와도 같은 id 를 두 번 넣지 않음
                seen.add(r[0]); add.append(r)
    tmp = f"{main_p}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as f:
        csv.writer(f).writerows([head] + base + add); f.flush(); os.fsync(f.fileno())
    os.replace(tmp, main_p)
    for q in parts:
        os.unlink(q)


def note_run(path, batch_size, num_gpus, tag):
    """실행 기록 json (지문 밖, 비교에 쓰지 않음; 2026-11-27): 이 폴더를 만든 실행들의 batch_size·num_gpus. 마지막 실행과 batch_size 가 다르면
    [warn] 만 찍고 이어 감 (batch 크기가 다르면 같은 seed 라도 영상·점수가 조금 다름 — gen 머리말 "batch 크기")."""
    runs, allr = [], []
    root = os.path.join(os.path.dirname(path), "gen_runs.json")
    for q in [SH.part_path(root, 0, 1)] + SH.part_paths(root):   # 이 폴더의 모든 실행 기록 (N 과 무관)
        try:
            rr = json.load(open(q)).get("runs", []) if os.path.exists(q) else []
        except (OSError, ValueError):
            rr = []
        allr += rr
        if q == path:
            runs = rr
    prev = [r.get("batch_size") for r in sorted(allr, key=lambda r: r.get("time", "")) if r.get("batch_size") is not None]
    if prev and prev[-1] != batch_size:
        print(f"[warn] [{tag}] {os.path.dirname(path)}: 이 폴더의 결과는 batch_size {prev[-1]} 로 만들어짐, 지금 {batch_size} → batch 크기가 다르면 "
              "결과가 조금 다를 수 있음 (그대로 이어 감)", flush=True)
    runs = (runs + [{"time": time.strftime("%Y-%m-%dT%H:%M:%S"), "batch_size": batch_size, "num_gpus": num_gpus}])[-200:]
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump({"runs": runs}, f, indent=1)
    os.replace(tmp, path)


def emb_ok(path):
    if not os.path.exists(path):
        return False
    try:
        e = torch.load(path, map_location="cpu", weights_only=True)
        return bool(torch.isfinite(e.float()).all())
    except Exception:
        return False


def items(prompts, n_seeds, seed0):
    return [(pid, p, seed0 + k, f"{pid}_s{seed0 + k}") for pid, p in prompts for k in range(n_seeds)]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True); ap.add_argument("--prompts", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--n_seeds", type=int, default=2); ap.add_argument("--seed0", type=int, default=0)
    ap.add_argument("--limit_prompts", type=int, default=0, help="앞 n prompt 만 (0 = 전부)")
    ap.add_argument("--backbone", default="wan", choices=["wan", "wan21", "cogvideox"])
    ap.add_argument("--H", type=int, default=None, help="없으면 wan 256 / cogvideox 480"); ap.add_argument("--W", type=int, default=None, help="wan 448 / cogvideox 720")
    ap.add_argument("--T", type=int, default=None, help="wan 17 / cogvideox 49")
    ap.add_argument("--nfe", type=int, default=None, help="wan 20 / cogvideox 50"); ap.add_argument("--guidance", type=float, default=None, help="wan 5 / cogvideox 6")
    ap.add_argument("--fps", type=int, default=None, help="wan 24 / cogvideox 8")
    ap.add_argument("--lora", default=""); ap.add_argument("--rank", type=int, default=None, help="없으면 wan 16 / cogvideox LoRA 옆 .json")
    ap.add_argument("--lora_alpha", type=float, default=None, help="cogvideox 만 (없으면 LoRA 옆 .json)")
    ap.add_argument("--batch_size", type=int, default=1, help="한 pipeline 호출의 video 수")
    ap.add_argument("--cpu_offload", type=int, default=1)
    SH.add_shard_args(ap)
    MG.add_args(ap)
    ap.add_argument("--adopt_legacy", type=int, default=0, help="1 = gen_conf.json 이 없는 Wan2.2 옛 폴더를 지금 조건으로 채택")
    ap.add_argument("--videos_dir", default="", help="mp4 를 여기에 바로 씀 (이름 = prompt 글의 hash; 없으면 <out>/videos). list·log·latent 는 --out")
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)   # 목록·조건 파일을 쓰기 전에
    if a.num_gpus > 1:
        MG.check_num_gpus(a.num_gpus)   # 보이는 GPU 가 모자라면 exit 2 (아무것도 쓰기 전)
    if a.batch_size < 1:
        raise SystemExit("[gen] --batch_size ≥ 1")
    cog = a.backbone == "cogvideox"
    if cog:
        from utils_local.lora_train import cogvideox as CG
        for k, v in CG.GEN_DEFAULTS.items():
            if getattr(a, k) is None:
                setattr(a, k, v)
        if a.lora:
            a.rank, a.lora_alpha = CG.lora_rank_alpha(a.lora, a.rank, a.lora_alpha)
        if (a.T - 1) % 8 or a.H % 16 or a.W % 16:
            raise SystemExit(f"[gen] cogvideox: T = 8N+1, H·W = 16 의 배수 (지금 {a.T}, {a.H}, {a.W})")
    else:
        dflt = {"H": 480, "W": 832, "T": 81, "nfe": 50, "guidance": 6.0, "fps": 16, "rank": 16} if a.backbone == "wan21" else {"H": 256, "W": 448, "T": 17, "nfe": 20, "guidance": 5.0, "fps": 24, "rank": 16}
        for k, v in dflt.items():                # wan21 기본 = 공식 t2v-1.3B (480×832×81, 50 step, CFG 6, 16 fps)
            if getattr(a, k) is None:
                setattr(a, k, v)
        if a.lora_alpha is not None:
            raise SystemExit("[gen] --lora_alpha 는 cogvideox 만")
        if a.backbone == "wan21" and (a.H % 16 or a.W % 16):
            raise SystemExit(f"[gen] wan21: H·W 는 16 의 배수 (지금 {a.H}, {a.W})")
    prompts = read_prompts(a.prompts)
    if a.limit_prompts:
        prompts = prompts[:a.limit_prompts]
    for sub in ("latents", "emb") if a.videos_dir else ("videos", "latents", "emb"):
        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
    if a.videos_dir:
        os.makedirs(a.videos_dir, exist_ok=True)
    todo_all = VO.named(items(prompts, a.n_seeds, a.seed0), a.videos_dir)
    check_ids([x[3] for x in todo_all], "video id")
    if not cog and a.T % 4 != 1:
        raise SystemExit(f"[gen] --T {a.T}: Wan2.2 는 T = 4k+1 (VAE 시간 압축 4) 만 그 길이로 생성됨")
    cp, conf = os.path.join(a.out, "gen_conf.json"), gen_conf(a)
    legacy = os.path.exists(os.path.join(a.out, "list.csv")) and not os.path.exists(cp)   # list 를 먼저 봄: 다른 shard 는 gen_conf 를 list 보다 먼저 씀
    if legacy and (a.backbone != "wan" or not a.adopt_legacy):      # 출처를 확인할 수 없는 옛 폴더를 지금 조건의 결과로 채택하지 않음 (Codex r1·r2)
        raise SystemExit(f"[gen] {a.out} 에 gen_conf.json 없이 list.csv 가 있음 → 옛 결과를 채택하지 않음 (다른 --out; Wan2.2 옛 폴더를 일부러 쓰려면 --adopt_legacy 1)")
    if os.path.exists(cp):
        old = json.load(open(cp))
        legacy = bool(old.pop("legacy_adopted", False))                # 비교에서 뺌 (기록용 표시)
        if old != conf:
            raise SystemExit(f"[gen] {cp} 의 생성 조건이 다름: { {k: (old.get(k), v) for k, v in conf.items() if old.get(k) != v} } "
                             "→ 옛 영상·latent·점수를 다른 조건의 결과로 쓰지 않게 멈춤 (다른 --out, 또는 옛 결과를 옮긴 뒤 다시)")
    lp = os.path.join(a.out, "list.csv")
    check_list(lp, todo_all)
    VO.check_shared(a.out, a.videos_dir, [x[3] for x in todo_all], conf, "gen")
    check_prompt_log(os.path.join(a.out, "prompt_log.json"), prompts)
    if os.environ.get("MG_WORKER") != "1":        # 실행 기록 (지문 밖; --num_gpus N 이면 부모가 실제 N 으로): 직접 shard 는 자기 파일 gen_runs.s<i>of<n>.json
        note_run(SH.part_path(os.path.join(a.out, "gen_runs.json"), a.shard_id, a.num_shards), a.batch_size, a.num_gpus, "gen")
    if legacy:                                   # gen_conf 가 없던 옛 폴더: 지금 조건을 그 폴더의 조건으로 기록 (같은 shell 이 만든 결과라는 가정, 표시해 둠)
        print(f"[gen] {cp} 가 없던 옛 폴더 → 지금 조건으로 기록 (legacy_adopted)", flush=True)
    tag = f"{os.getpid()}"
    with open(f"{cp}.tmp.{tag}", "w") as f:
        json.dump(dict(conf, legacy_adopted=True) if legacy else conf, f, indent=1)
    os.replace(f"{cp}.tmp.{tag}", cp)
    with open(f"{lp}.tmp.{tag}", "w", newline="") as f:        # 목록은 shard 와 상관없이 전체 (shard 마다 같은 내용)
        w = csv.writer(f); w.writerow(["video", "prompt_id", "seed", "prompt"])
        for pid, p, s, vid in todo_all:
            w.writerow([VO.list_entry(a.out, a.videos_dir, vid), pid, s, p])
    os.replace(f"{lp}.tmp.{tag}", lp)
    mp4 = lambda vid: VO.video_path(a.out, a.videos_dir, vid)
    done = lambda vid: os.path.exists(mp4(vid)) and (bool(a.videos_dir) or os.path.exists(os.path.join(a.out, "latents", f"{vid}.pt")))     # --videos_dir: 다른 실행이 만든 영상은 latent 가 여기 없음
    if a.num_gpus > 1:                            # GPU N 장 (common/multi_gpu.py): worker 마다 항목 k % N, --batch_size 는 GPU 당. 조건·목록은 위에서 이 process 가 씀
        if a.num_shards > 1:
            raise SystemExit("[gen] --num_gpus 와 --num_shards 는 함께 쓰지 않음")
        rc = MG.run_on_gpus("utils_local.jepa_reward.gen", argv if argv is not None else sys.argv[1:], a.num_gpus, os.path.join(a.out, "log"),
                            done_fn=lambda: sum(done(x[3]) for x in todo_all), total=len(todo_all), desc=f"gen ×{a.num_gpus}gpu")
        if rc:
            return rc
        merge_gen_logs(a.out)
        miss = [x[3] for x in todo_all if not done(x[3])]
        if miss:
            print(f"[gen] 끝나지 않은 video {len(miss)} 개 (예 {miss[:3]}) → 같은 명령으로 이어서", flush=True); return 1
        print(f"[Done] gen ×{a.num_gpus}gpu -> {a.out}", flush=True)
        return 0
    mine = SH.shard_items(todo_all, a.shard_id, a.num_shards, a.batch_size)     # 이 shard 의 항목: batch 통째로 (batch 구성이 N = 1 과 같게; num_shards 1 이면 전부)
    todo = [x for x in mine if not done(x[3])]
    mine_p = {x[0] for x in mine}
    need_emb = [(pid, p) for pid, p in prompts if not emb_ok(os.path.join(a.out, "emb", f"{pid}.pt")) and (not a.videos_dir or pid in {x[0] for x in todo})
                and (a.num_shards == 1 or pid in mine_p)]
    sh = f" shard {a.shard_id}/{a.num_shards}" if a.num_shards > 1 else ""
    print(f"[gen]{sh} {len(mine) - len(todo)} done, {len(todo)} to do, emb {len(need_emb)} to do -> {a.out} (lora={a.lora or 'none'})", flush=True)
    if not todo and not need_emb:
        if a.num_shards == 1 and a.num_gpus == 1:
            merge_gen_logs(a.out)
        return 0
    if cog:
        pipe = CG.load_pipeline(a.ckpt, a.lora or None, a.rank, a.lora_alpha, cpu_offload=bool(a.cpu_offload))
    else:
        pipe = wan.load_pipeline(a.ckpt, a.lora or None, a.rank, cpu_offload=bool(a.cpu_offload))
    dev = pipe._execution_device
    for pid, p in need_emb:
        with torch.no_grad():
            emb, _ = pipe.encode_prompt(p, do_classifier_free_guidance=False, max_sequence_length=226 if cog else 512, device=dev)
        e = emb[0].to(torch.bfloat16).cpu()
        if not torch.isfinite(e.float()).all():
            raise SystemExit(f"[gen] {pid}: prompt embedding 이 유한하지 않음")
        ep = os.path.join(a.out, "emb", f"{pid}.pt")
        torch.save(e, f"{ep}.tmp.{os.getpid()}"); os.replace(f"{ep}.tmp.{os.getpid()}", ep)
    bad = []
    log = SH.part_path(os.path.join(a.out, "gen_log.csv"), a.shard_id, a.num_shards); new = not os.path.exists(log)
    if not new:                                   # 끊겨 개행 없이 남은 마지막 줄을 떼고 이어 씀 (다음 줄이 그 줄에 붙지 않게)
        with open(log, "rb+") as f:
            data = f.read()
            if data and not data.endswith(b"\n"):
                f.truncate(data.rfind(b"\n") + 1)
    bar = SH.progress(len(mine), len(mine) - len(todo), f"gen{sh}", "video")
    with open(log, "a", newline="") as fl, bar:
        lw = csv.writer(fl)
        if new:
            lw.writerow(["id", "sec", "peak_vram_mib", "batch", "lora"])
        # batch = 이 shard 목록 (mine) 의 고정된 묶음: 이어 할 때도 일부만 끝난 batch 는 통째로 다시 돌려 (끝난 항목은 저장하지 않음)
        #   batch 구성이 끊기지 않은 실행과 같게 (batch 모양에 따라 영상이 조금 달라지므로; 머리말 "batch 크기")
        chunks = [mine[s:s + a.batch_size] for s in range(0, len(mine), a.batch_size)]
        for chunk in (c for c in chunks if any(not done(x[3]) for x in c)):
            last = {}

            def keep(pipe_, i, t, kw):  # 마지막 step 뒤 latent (scheduler.step 다음 값) 을 잡아 둠
                last["z"] = kw["latents"]
                return kw
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats()
            t0 = time.time()
            if cog:                                               # inference/generate.py:60·84 (seed 마다 CPU generator; 한 장씩과 같은 noise)
                torch.manual_seed(chunk[0][2])
                out = pipe(prompt=[x[1] for x in chunk], height=a.H, width=a.W, num_frames=a.T, num_inference_steps=a.nfe,
                           guidance_scale=a.guidance, use_dynamic_cfg=True, max_sequence_length=226, output_type="np",
                           generator=[torch.Generator().manual_seed(x[2]) for x in chunk],
                           callback_on_step_end=keep, callback_on_step_end_tensor_inputs=["latents"])
            else:
                out = pipe(prompt=[x[1] for x in chunk], negative_prompt=[wan.NEG] * len(chunk), height=a.H, width=a.W, num_frames=a.T,
                           num_inference_steps=a.nfe, guidance_scale=a.guidance, max_sequence_length=512, output_type="np",
                           generator=[torch.Generator("cpu").manual_seed(x[2]) for x in chunk],
                           callback_on_step_end=keep, callback_on_step_end_tensor_inputs=["latents"])
            sec = (time.time() - t0) / len(chunk)
            peak = torch.cuda.max_memory_allocated() / (1 << 20) if torch.cuda.is_available() else 0
            n_bad = len(bad)
            for k, (pid, p, seed, vid) in enumerate(chunk):
                if done(vid):                     # 같은 batch 의 이미 끝난 항목 (batch 구성을 지키려고 함께 돌렸을 뿐)
                    continue
                if not (torch.isfinite(last["z"][k].float()).all() and math.isfinite(float(out.frames[k].sum()))):
                    bad.append(vid); print(f"[gen] {vid}: latent·frame 이 유한하지 않음 → 저장 안 함 (완료로 치지 않음)", flush=True); continue
                zp = os.path.join(a.out, "latents", f"{vid}.pt")
                zk = last["z"][k].permute(1, 0, 2, 3) if cog else last["z"][k]        # CogVideoX [F, C, h, w] → [C, F, h, w] (학습 data 와 같은 축)
                torch.save(zk.to(torch.bfloat16).cpu(), zp + ".tmp"); os.replace(zp + ".tmp", zp)
                wan.write_mp4(mp4(vid), out.frames[k], a.fps)
                lw.writerow([vid, f"{sec:.1f}", f"{peak:.0f}", len(chunk), a.lora or ""]); fl.flush()
                print(f"[gen] {vid}  {sec:.1f} s  peak {peak:.0f} MiB", flush=True)
            bar.update(sum(1 for x in chunk if x in todo) - (len(bad) - n_bad))   # 이번에 저장한 것만
    if bad:
        print(f"[gen] 실패: 유한하지 않은 video {len(bad)} 개 {bad[:5]}", flush=True)
        return 1
    if a.num_shards == 1:
        merge_gen_logs(a.out)                     # GPU N 장으로 돌다 끊긴 뒤 N = 1 로 끝낸 경우의 남은 shard log
    print(f"[Done] gen -> {a.out}", flush=True)
    return 0


def _cli():
    """직접 실행: SIGTERM·Ctrl-C = "중단" (exit 130; 끝난 video 는 tmp → rename 으로 남아 같은 명령으로 이어 함)."""
    import signal
    signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt()))
    try:
        return main()
    except KeyboardInterrupt:
        print("[gen] 중단 (신호; 같은 명령으로 이어서)", flush=True)
        return 130


if __name__ == "__main__":
    raise SystemExit(_cli())
