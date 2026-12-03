"""[motive] VBench Dynamic Degree (공식 code 그대로, baselines/VBench @ fd18b3d; 출처 baselines/SOURCE_VBench.md): 영상마다 움직임 0/1.

  python -m utils_local.motive.dynamic_degree --videos <mp4 폴더> --out <eval dir> --record <record dir> \
      --raft ckpt/original_ckpt/evaluator/vbench/raft/models/raft-things.pth [--batch_size 1] [--num_gpus N] [--device cuda]

VBench 그대로 쓰는 것 (vbench.dynamic_degree.DynamicDegree 의 method 를 그대로 부름):
  RAFT (small False, mixed_precision False, alternate_corr False; compute_dynamic_degree 의 args) · get_frames (cv2, fps 에서 interval =
  max(1, round(fps/8)) 마다 1 frame) · set_params (thres = 6.0·(짧은 변/256), count_num = round(4·(frame 수/16))) · InputPadder ·
  model(iters=20, test_mode=True) · get_score (흐름 크기 상위 5% 평균) · check_move (thres 를 넘는 쌍이 count_num 개 이상이면 1).
  VBench infer() 는 0/1 만 돌려주므로 같은 순서로 부르고 쌍마다 점수도 남김 (dynamic 은 check_move 의 값 그대로).
  --batch_size B: 이웃 frame 쌍 B 개를 RAFT 한 번에 (VBench 는 1; RAFT 는 sample 마다 독립이라 같은 값 — 기본 1 = VBench 그대로).
출력:
  <record>/<영상 stem>.json   영상마다 {video, dynamic, n_pairs, scores, thres, count_num, cond} (tmp → rename; 이어 하기 단위)
  <out>/dynamic_degree.jsonl  영상마다 {video, dynamic (0/1), n_pairs, score_mean, score_median, score_max, n_above, thres, count_num} (이름 순)
  <out>/dynamic_degree.json   {mean (= VBench dynamic_degree 점수), n, cond}
유한성: RAFT flow·쌍 점수가 유한하지 않은 영상은 record 를 쓰지 않고 끝에 exit 1 (NaN 을 정지 영상으로 저장·재사용하지 않음; Codex r1).
이어 하기: record 의 json 이 있고 cond (RAFT 가중치 지문·영상 지문·code 판) 가 같으면 건너뜀. --num_gpus N: 영상 k → GPU k % N (multi_gpu),
  worker 는 자기 영상의 record 만 씀 → 부모가 모두 있는지 보고 jsonl·json 을 만듦.
"""
import argparse
import hashlib
import json
import math
import os
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
VBENCH = os.path.join(ROOT, "baselines", "VBench")
CODE = "motive.dynamic_degree v1 (vbench fd18b3d DynamicDegree)"


class _EasyDict(dict):
    """easydict 가 없는 env 용 (VBench 는 import 만 하고 RAFT 는 args.x 와 'x' in args 만 씀)."""
    __getattr__ = dict.__getitem__

    def __setattr__(self, k, v):
        self[k] = v


def vbench_dd():
    """vbench.dynamic_degree 모듈과 InputPadder (sys.path 에 baselines/VBench)."""
    if VBENCH not in sys.path:
        sys.path.insert(0, VBENCH)
    try:
        import easydict  # noqa: F401
    except ImportError:
        import types
        m = types.ModuleType("easydict"); m.EasyDict = _EasyDict; sys.modules["easydict"] = m
    import vbench.dynamic_degree as VD
    from vbench.third_party.RAFT.core.utils_core.utils import InputPadder
    return VD, InputPadder


def load_engine(raft, device):
    """→ (DynamicDegree, InputPadder). args = VBench compute_dynamic_degree 와 같음."""
    VD, padder = vbench_dd()
    args = sys.modules["easydict"].EasyDict({"model": raft, "small": False, "mixed_precision": False, "alternate_corr": False})
    return VD.DynamicDegree(args, device), padder


def file_fp(path, chunk=1 << 22):
    """파일 전체 sha256 앞 16 자 (RAFT 가중치 지문; Codex r3 — 앞뒤 일부만 보면 가운데가 바뀐 가중치의 옛 점수를 다시 씀)."""
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(chunk), b""):
            h.update(b)
    return h.hexdigest()[:16]


def worker_argv(argv):
    """--num_gpus N 의 worker 인자: worker 는 GPU 하나만 보므로 --device cuda:k → cuda (Codex r3). cpu 는 그대로."""
    out, i = [], 0
    while i < len(argv):
        x = argv[i]
        if x == "--device" and i + 1 < len(argv):
            out += ["--device", "cpu" if argv[i + 1] == "cpu" else "cuda"]; i += 2; continue
        if x.startswith("--device="):
            out.append("--device=" + ("cpu" if x.split("=", 1)[1] == "cpu" else "cuda")); i += 1; continue
        out.append(x); i += 1
    return out


def video_fp(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]


class NotFinite(ValueError):
    pass


def score_video(dd, padder_cls, path, batch_size=1):
    """VBench DynamicDegree.infer 와 같은 순서 → (dynamic 0/1, 쌍마다 점수, params)."""
    import torch
    with torch.no_grad():
        frames = dd.get_frames(path)                                   # mp4 (VBench infer 의 .mp4 경로)
        dd.set_params(frame=frames[0], count=len(frames))
        pairs = list(zip(frames[:-1], frames[1:]))
        scores = []
        for s in range(0, len(pairs), batch_size):
            chunk = pairs[s:s + batch_size]
            padder = padder_cls(chunk[0][0].shape)                     # 쌍마다 같은 크기 (같은 영상)
            p = [padder.pad(a, b) for a, b in chunk]
            i1, i2 = torch.cat([x[0] for x in p]), torch.cat([x[1] for x in p])
            _, flow_up = dd.model(i1, i2, iters=20, test_mode=True)
            if not bool(torch.isfinite(flow_up).all()):
                raise NotFinite(f"RAFT flow 가 유한하지 않음 (frame 쌍 {s}..{s + len(chunk) - 1})")
            for j in range(len(chunk)):
                x = float(dd.get_score(i1[j:j + 1], flow_up[j:j + 1]))
                if not math.isfinite(x):
                    raise NotFinite(f"점수가 유한하지 않음 (frame 쌍 {s + j})")
                scores.append(x)
        move = dd.check_move(scores)
    return int(bool(move)), scores, dict(dd.params)


def summarize(rec):
    s = np.asarray(rec["scores"], float)
    st = (lambda f: float(f(s)) if len(s) else None)
    return {"video": rec["video"], "dynamic": rec["dynamic"], "n_pairs": len(s), "score_mean": st(np.mean), "score_median": st(np.median),
            "score_max": st(np.max), "n_above": int((s > rec["thres"]).sum()), "thres": rec["thres"], "count_num": rec["count_num"]}


def rec_path(record, video):
    return os.path.join(record, os.path.splitext(video)[0] + ".json")


def read_rec(path, cond):
    try:
        r = json.load(open(path))
    except (OSError, ValueError):
        return None
    sc = r.get("scores")
    ok = isinstance(sc, list) and all(isinstance(x, (int, float)) and math.isfinite(x) for x in sc)
    return r if ok and r.get("cond") == cond and r.get("dynamic") in (0, 1) else None


def cond_of(raft_fp, vpath):
    return {"code": CODE, "raft_fp": raft_fp, "video_sha": video_fp(vpath)}


def write_json(path, obj):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def main(argv=None, loader=None):
    from utils_local.common import multi_gpu as MG
    from utils_local.common import shard as SH
    from utils_local.common.progress import pbar
    ap = argparse.ArgumentParser()
    ap.add_argument("--videos", required=True); ap.add_argument("--out", required=True); ap.add_argument("--record", required=True)
    ap.add_argument("--raft", default=os.path.join(ROOT, "ckpt/original_ckpt/evaluator/vbench/raft/models/raft-things.pth"))
    ap.add_argument("--batch_size", type=int, default=1, help="RAFT 한 번에 넣는 이웃 frame 쌍 수 (1 = VBench 그대로)")
    ap.add_argument("--device", default="cuda")
    SH.add_shard_args(ap); MG.add_args(ap)
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    if a.batch_size < 1:
        raise SystemExit("[dynamic_degree] --batch_size ≥ 1")
    if not os.path.isdir(a.videos):
        raise SystemExit(f"[dynamic_degree] 영상 폴더 없음: {a.videos}")
    if not os.path.isfile(a.raft):
        raise SystemExit(f"[dynamic_degree] RAFT 가중치 없음: {a.raft}")
    vids = sorted(f for f in os.listdir(a.videos) if f.endswith(".mp4"))
    if not vids:
        raise SystemExit(f"[dynamic_degree] mp4 가 없음: {a.videos}")
    from utils_local.motive.outpath import check_out
    check_out(a.record, "dynamic_degree"); check_out(a.out, "dynamic_degree")   # 출력은 ROOT/workdir·ckpt 아래만 (Codex r4)
    os.makedirs(a.record, exist_ok=True)
    raft_fp = file_fp(a.raft)
    conds = {v: cond_of(raft_fp, os.path.join(a.videos, v)) for v in vids}
    done = lambda v: read_rec(rec_path(a.record, v), conds[v]) is not None
    if a.num_gpus > 1:
        if a.num_shards > 1:
            raise SystemExit("[dynamic_degree] --num_gpus 와 --num_shards 는 함께 쓰지 않음")
        MG.check_num_gpus(a.num_gpus)
        rc = MG.run_on_gpus("utils_local.motive.dynamic_degree", worker_argv(argv if argv is not None else sys.argv[1:]), a.num_gpus,
                            os.path.join(a.record, "log"), done_fn=lambda: sum(done(v) for v in vids), total=len(vids), desc=f"dynamic_degree ×{a.num_gpus}gpu")
        if rc:
            return rc
    else:
        if a.num_shards > 1 and a.device.startswith("cuda:"):           # 직접 shard 로 부른 worker: 보이는 GPU 하나 = cuda
            a.device = "cuda"
        mine = SH.shard_items(vids, a.shard_id, a.num_shards)
        todo = [v for v in mine if not done(v)]
        print(f"[dynamic_degree] {len(mine) - len(todo)} done, {len(todo)} to do -> {a.record}", flush=True)
        if todo:
            dd, padder = (loader or load_engine)(a.raft, a.device)
            failed = []
            for v in pbar(todo, desc="[dynamic_degree] 영상", unit="영상"):
                try:
                    move, scores, prm = score_video(dd, padder, os.path.join(a.videos, v), a.batch_size)
                except NotFinite as e:                                 # 완료 기록을 남기지 않음 (Codex r1) → 끝에 실패
                    failed.append(v); print(f"[dynamic_degree] {v}: {e} → 기록 안 함", flush=True); continue
                write_json(rec_path(a.record, v), {"video": v, "dynamic": move, "n_pairs": len(scores), "scores": scores,
                                                   "thres": float(prm["thres"]), "count_num": int(prm["count_num"]), "cond": conds[v]})
            if failed:
                print(f"[dynamic_degree] 실패 (유한하지 않음) {len(failed)} 개: {failed[:5]}", flush=True); return 1
        if a.num_shards > 1:
            return 0                                                   # 합치기는 부모 (또는 shard 없이 다시 부름)
    recs = [read_rec(rec_path(a.record, v), conds[v]) for v in vids]
    miss = [v for v, r in zip(vids, recs) if r is None]
    if miss:
        print(f"[dynamic_degree] 점수 없는 영상 {len(miss)} (예 {miss[:3]}) → 같은 명령으로 이어서", flush=True); return 1
    os.makedirs(a.out, exist_ok=True)
    jp = os.path.join(a.out, "dynamic_degree.jsonl")
    with open(f"{jp}.tmp.{os.getpid()}", "w") as f:
        for r in recs:
            f.write(json.dumps(summarize(r)) + "\n")
    os.replace(f"{jp}.tmp.{os.getpid()}", jp)
    mean = float(np.mean([r["dynamic"] for r in recs]))
    write_json(os.path.join(a.out, "dynamic_degree.json"), {"mean": mean, "n": len(recs), "cond": {"code": CODE, "raft_fp": raft_fp}})
    print(f"[Done] dynamic_degree mean {mean:.3f} (n {len(recs)}) -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
