"""AllTracker → MOTIVE motion mask (clip 마다 <flow_dir>/<id>.npz).

  python -m utils_local.motive.flow --list <csv: id,video> --video_root <dir> --out <flow_dir> --T 81 --fps 16 --H 480 --W 832 \
      --flow_mode pair|track0|delta --batch_size B --num_gpus N --device cuda [--limit n] \
      [--tracker_ckpt ckpt/original_ckpt/flow/alltracker/alltracker.pth] [--pair_batch 8]

clip: clip_io.load_clip (fps 재표집 + 짧은 변 resize + 가운데 crop) — latents.py 와 같은 frame. AllTracker 는 clip 해상도 H×W 그대로 (8 의 배수),
  Net(16, init_weights=False) + alltracker.pth (state_dict['model'], strict). 공식 code 가 안에서 .cuda() 를 불러 cuda 전용.
flow_mode (논문의 모호함: §2.1 은 "인접 frame 사이 optical flow" 로 motion 을 말하고, §3.4 는 AllTracker 출력 A ∈ R^{F×H×W×4} 의
  D_f = A[...,0:2] 를 씀 — AllTracker 의 기본 출력은 frame 0 기준 dense track 이라 두 읽기가 다름):
  pair  (기본, §2.1 읽기 + Codex r2): 인접 frame 의 backward optical flow. (f, f−1) 순서의 2-frame clip 을 AllTracker 에 넣으면
          flow_{f→f−1} 이 frame f 의 pixel 좌표에 정의됨 → M_f = ‖flow_{f→f−1}‖ 가 frame f 의 latent 위치와 맞음 (forward flow
          flow_{f−1→f} 는 frame f−1 좌표라 frame f 에 놓으려면 forward warp 가 필요해 쓰지 않음). frame 0 은 (0, 1) 쌍의 ‖flow_{0→1}‖.
          쌍 T 개를 --pair_batch 개씩 batch.
  track0 (§3.4 글자 그대로, 비권장): forward_sliding(clip [B,T,3,H,W], iters=4) → frame 0 → f 변위 D_f, M_f = ‖D_f‖ (D_0 = 0).
          D_f 는 frame 0 의 pixel 좌표 (점의 출발 위치) 라 frame f 에서 움직인 물체가 아니라 그 출발 자리를 가중함.
  delta (비권장): 같은 출력에서 M_f = ‖D_f − D_{f−1}‖ (역시 frame 0 좌표; M_0 = 0).
  기본값 결정 (2026-11-29, coordinator): pair 유지. Codex r2 (CRITICAL: track0 은 frame 0 좌표라 움직인 물체가 아닌 출발 자리를 가중) 와
  r3 (논문 Eq.12 글자 그대로는 전체 clip AllTracker 출력 = track0) 가 갈림 → 둘 다 선택지 (--flow_mode track0 = 논문 글자 그대로 재현용).
mask: mask.motion_mask (→ 전역 min-max → latent grid [F_lat, H/16, W/16]).
출력 <id>.npz = {mask f16 [F_lat,h,w], mag_mean, mag_min, mag_max (정규화 전 M), flow_mode, conf_fp} (tmp → os.replace).
이어 하기: npz 가 있고 conf_fp (전처리 PREP·T·fps·H·W·mode·tracker 가중치 전체 sha256·원 영상 내용 (크기 + sha256)) 가 같으면 건너뜀.
  (큰 파일의 sha 는 common.content_sha 의 cache json (workdir/_cache/file_sha.json) 에 (realpath, size, mtime_ns) 로 기억.)
frame 이 모자란 clip → 옛 npz 를 지우고 <flow_dir>/_skipped.jsonl 에 적음. skip 은 지금 conf_fp 와 같은 기록만 인정하고, 인정할 때
  다른 설정의 npz 가 남아 있으면 지움. 계산에 성공하면 그 id 의 옛 skip 기록을 무효화 (common.unskip).
출력 --out 은 motive.outpath.check_out 으로 ROOT/workdir 아래만.
--device cuda:k → torch.cuda.set_device(k). --num_gpus N > 1: multi_gpu.run_on_gpus (worker = shard_items(block=batch_size))
  → 모두 끝나면 목록 전부 (npz 또는 skipped) 있는지 확인 (없으면 rc 3).
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import torch

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH
from utils_local.common.progress import pbar
from utils_local.motive import clip_io, common as C, mask as MK

ALLTRACKER = os.path.join(C.ROOT, "baselines", "alltracker")
DEF_CKPT = os.path.join("ckpt", "original_ckpt", "flow", "alltracker", "alltracker.pth")
VERSION = "motive.flow v3"


def load_tracker(ckpt_path, device):
    """→ track(video uint8 [B,T,3,H,W], mode, pair_batch) → flows float32 CPU [B,T,H,W,2] (pixel).
      mode track0·delta: frame 0 → f 변위 (forward_sliding 그대로; frame 0 좌표).
      pair: [:, f] = flow_{f→f−1} (frame f 좌표; 2-frame (f, f−1)), [:, 0] = flow_{0→1} (frame 0 좌표; 2-frame (0, 1)).
    AllTracker 공식 code 는 get_fmaps 안에서 .cuda() 를 부름 → cuda 전용 (cpu 로는 못 돎; 시험은 가짜 tracker)."""
    if torch.device(device).type != "cuda":
        raise SystemExit(f"[flow] AllTracker 는 cuda 전용 (공식 code 가 .cuda() 를 부름): --device {device}")
    if ALLTRACKER not in sys.path:
        sys.path.insert(0, ALLTRACKER)
    from nets.alltracker import Net                                      # baselines/alltracker (공식 code 그대로)
    net = Net(16, init_weights=False)                                   # True 면 torchvision ImageNet 가중치를 내려받음 (폐쇄망 실패) — 어차피 아래에서 덮어씀
    sd = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    net.load_state_dict(sd["model"], strict=True)
    dev = torch.device(device)
    net.to(dev).eval().requires_grad_(False)

    def track(video, mode="track0", pair_batch=8):
        with torch.no_grad():
            if mode != "pair":
                flows, _, _, _ = net.forward_sliding(video.to(dev).float(), iters=4, sw=None, is_training=False)
                return flows.float().cpu().permute(0, 1, 3, 4, 2).contiguous()
            B, T = video.shape[:2]
            out = torch.zeros(B, T, video.shape[3], video.shape[4], 2)
            pairs = [(b, f, f - 1 if f > 0 else 1) for b in range(B) for f in range(T)]       # (clip, 기준 frame, 상대 frame)
            for k in range(0, len(pairs), pair_batch):
                pk = pairs[k:k + pair_batch]
                x = torch.stack([video[b, [f, g]] for b, f, g in pk]).to(dev).float()        # [P, 2, 3, H, W]: frame f 좌표의 f → g flow
                fl, _, _, _ = net.forward_sliding(x, iters=4, sw=None, is_training=False)     # T = 2 → [P, 2, H, W]
                fl = fl.float().cpu().permute(0, 2, 3, 1)
                for j, (b, f, _) in enumerate(pk):
                    out[b, f] = fl[j]
            return out
    return track


def parse(argv):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--list", required=True); ap.add_argument("--video_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=81); ap.add_argument("--fps", type=int, default=16)
    ap.add_argument("--H", type=int, default=480); ap.add_argument("--W", type=int, default=832)
    ap.add_argument("--flow_mode", default="pair", choices=["pair", "track0", "delta"],
                    help="pair = 인접 frame backward optical flow ‖flow_{f→f−1}‖ (frame f 좌표; 기본), track0 = AllTracker frame 0 기준 변위 (frame 0 좌표, 비권장), delta = 그 차")
    ap.add_argument("--pair_batch", type=int, default=8, help="pair 모드에서 한 번에 AllTracker 에 넣는 frame 쌍 수")
    ap.add_argument("--batch_size", type=int, default=1, help="한 번에 AllTracker 에 넣는 clip 수 (GPU 당)")
    ap.add_argument("--device", default="cuda"); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--tracker_ckpt", default=DEF_CKPT, help="AllTracker 가중치 (상대 경로는 실행 위치와 무관하게 ROOT 기준)")
    ap.add_argument("--read_workers", type=int, default=4, help="batch 안 영상 decode thread 수")
    MG.add_args(ap); SH.add_shard_args(ap)
    a = ap.parse_args(argv)
    SH.check_shard(a.shard_id, a.num_shards)
    if a.T % 4 != 1 or a.T < 5 or a.H % 16 or a.W % 16:
        raise SystemExit(f"[flow] T={a.T} (4k+1, 5 이상), H={a.H}·W={a.W} (16 의 배수) 여야 함")
    if a.batch_size < 1 or a.pair_batch < 1:
        raise SystemExit("[flow] --batch_size·--pair_batch 는 1 이상")
    C.check_device(a, "flow")
    return a


def conf_of(a, row, tracker_fp):
    return C.fp({"v": VERSION, "prep": clip_io.PREP, "T": a.T, "fps": a.fps, "H": a.H, "W": a.W, "mode": a.flow_mode,
                 "tracker": tracker_fp, "src": C.src_fp(a.video_root, row["video"])})


def npz_conf(path):
    try:
        with np.load(path) as z:
            return str(z["conf_fp"])
    except Exception:
        return None


def status(a, rows, tracker_fp, clean=False):
    """→ (done ids, skipped ids) (지금 conf_fp 와 같은 것만). clean=True 면 skip 을 인정한 id 의 다른 설정 npz 를 지움."""
    sk = C.read_skipped(a.out)
    done, skip = set(), set()
    for r in rows:
        cf = conf_of(a, r, tracker_fp)
        p = os.path.join(a.out, r["id"] + ".npz")
        if npz_conf(p) == cf:
            done.add(r["id"])
        elif sk.get(r["id"]) == cf:
            skip.add(r["id"])
            if clean:
                C.remove_quiet(p)
    return done, skip


def save_npz(path, m, st, mode, cf):
    C.atomic_write(path, lambda f: np.savez(f, mask=m.cpu().numpy().astype(np.float16), mag_mean=np.float32(st["mag_mean"]),
                                             mag_min=np.float32(st["mag_min"]), mag_max=np.float32(st["mag_max"]),
                                             flow_mode=np.array(mode), conf_fp=np.array(cf)))


def main(argv=None, tracker_loader=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parse(argv)
    rows = C.read_rows(a.list, ["id", "video"], a.limit)
    ck = a.tracker_ckpt if os.path.isabs(a.tracker_ckpt) else os.path.join(C.ROOT, a.tracker_ckpt)     # 상대 경로는 늘 ROOT 기준
    from utils_local.motive.outpath import check_out
    check_out(a.out, "flow")                                            # 결과는 ROOT/workdir 아래만 (realpath; symlink 탈출도 잡음)
    tfp = C.file_sha(ck)
    os.makedirs(a.out, exist_ok=True)
    if a.num_gpus > 1:
        n = len(rows)
        rc = MG.run_on_gpus("utils_local.motive.flow", argv, a.num_gpus, os.path.join(a.out, "_log"),
                            done_fn=lambda: sum(len(s) for s in status(a, rows, tfp)), total=n, desc=f"[flow] ×{a.num_gpus}gpu")
        if rc:
            return rc
        d, s = status(a, rows, tfp)
        miss = [r["id"] for r in rows if r["id"] not in d and r["id"] not in s]
        if miss:
            print(f"[flow] 없는 mask {len(miss)}/{n} (예 {miss[:3]}) → 같은 명령으로 다시", file=sys.stderr, flush=True); return 3
        print(f"[Done] flow: {len(d)} mask, frame 부족 {len(s)} -> {a.out}", flush=True); return 0
    mine = SH.shard_items(rows, a.shard_id, a.num_shards, block=a.batch_size)
    d, s = status(a, mine, tfp, clean=True)
    todo = [r for r in mine if r["id"] not in d and r["id"] not in s]
    print(f"[flow] {len(mine) - len(todo)} done, {len(todo)} to do (shard {a.shard_id}/{a.num_shards}, mode {a.flow_mode}) -> {a.out}", flush=True)
    if not todo:
        return 0
    if tfp is None and tracker_loader is None and not os.environ.get("MOTIVE_TRACKER_FACTORY"):
        raise SystemExit(f"[flow] AllTracker 가중치가 없음: {ck}")
    dev = C.setup_device(a.device)
    track = (tracker_loader or C.factory("MOTIVE_TRACKER_FACTORY", load_tracker))(ck, a.device)
    F_lat, h, w = (a.T - 1) // 4 + 1, a.H // 16, a.W // 16
    bar = SH.progress(len(mine), len(mine) - len(todo), f"[flow] s{a.shard_id}", "clip")
    for b in C.batches(todo, a.batch_size):
        t0 = time.time()
        clips = C.parallel_map(lambda r: clip_io.load_clip(os.path.join(a.video_root, r["video"]), a.T, a.fps, a.H, a.W), b, a.read_workers)
        ok = []
        for r, x in zip(b, clips):
            if x is None:                                                      # 옛 npz 가 남아 뒤 단계가 쓰지 않게 지움
                C.remove_quiet(os.path.join(a.out, r["id"] + ".npz"))
                C.add_skipped(a.out, r["id"], conf_of(a, r, tfp), f"frame < T={a.T} @ {a.fps} fps")
                print(f"[flow] {r['id']}: frame 부족, 건너뜀", flush=True); bar.update(1)
            else:
                ok.append((r, x))
        if not ok:
            continue
        flows = track(torch.stack([x for _, x in ok]), a.flow_mode, a.pair_batch)                     # [B, T, H, W, 2]
        if tuple(flows.shape) != (len(ok), a.T, a.H, a.W, 2):
            raise SystemExit(f"[flow] tracker 출력 모양 {tuple(flows.shape)} ≠ {(len(ok), a.T, a.H, a.W, 2)}")
        for (r, _), fl in zip(ok, flows):
            if not torch.isfinite(fl).all():
                raise SystemExit(f"[flow] {r['id']}: flow 에 NaN·Inf")
            m, st = MK.motion_mask(fl.to(dev), a.flow_mode, F_lat, h, w)
            save_npz(os.path.join(a.out, r["id"] + ".npz"), m, st, a.flow_mode, conf_of(a, r, tfp))
            C.unskip(a.out, r["id"])
            bar.update(1)
        bar.set_postfix_str(f"{(time.time() - t0) / len(b):.1f}s/clip")
    bar.close()
    print(f"[Done] flow shard {a.shard_id}/{a.num_shards}: {len(mine)} clip -> {a.out}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
