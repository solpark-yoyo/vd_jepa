"""[motive] wmreward arm: WMReward (Yuan et al., CVPR 2026) 공식 surprise 를 pool clip 마다 잼 (GPU). 선택은 select.py wmreward (CPU).

  python -m utils_local.motive.wmreward_pool --pool_list <lists/pool_valid.csv> --video_root <OpenVid 원본 폴더> \
      --out <_data/<data key>/record/wmreward/scores.jsonl> [--center_sec 4.0] [--batch_size 4] [--num_gpus N] [--device cuda]
  출력: scores.jsonl (clip 마다 한 줄 {id, video, surprise, one_minus_surprise (공식 similarity 와 같은 값; scorer 는
        layer_norm 특징의 loss_exp 2 거리라 정확히 cos 가 아님), n_frames, src_fps, video_sha, sec, peak_vram_mib}),
        scores.csv (id, surprise, video_sha = 원본 전체 sha256; pool 목록 순서; 모두 끝났을 때만 — select wmreward 의 입력), condition.json (scorer 조건
        + wmreward_bon.py·이 파일·공식 utils.py 의 source sha256). condition.json 없이 옛 점수·조각이 있으면 멈춤. append 전에 끊긴 마지막 줄을 자름,
        이어 하기는 모든 N 의 조각 완료 기록을 읽음, --device cuda:k 는 torch.cuda.set_device(k), 파생 경로 (조각·log) 도 workdir·symlink 검사.
        pool 옆 lists.json 의 min_seconds ≥ --center_sec 이어야 함 (아니면 멈춤).

scorer = 이식판 utils_local/physical_aware/wmreward_bon.py 그대로 (다시 짜지 않음): load_official·build_models (V-JEPA 2 ViT-L, 공식 hub builder,
  target_encoder = deepcopy(encoder)), set_deterministic(42), frames_to_tensor (/127.5 − 1), surprise() = 공식 compute_vjepa_loss_sliding_window
  (img 256, window 16, causal context 8 frame, stride 4, mode 'max' = window 중 최대; generator_i2v_multinode.py rejection 의 argparse 기본값).
  condition.json = wmreward_bon.condition (공식 commit·모델 sha256·scorer) + clip 조건 → 다르면 멈춤.
wmreward_bon score 를 그대로 부르지 않는 까닭: 그 명령은 영상 전 frame 을 읽음 (공식 load_video). pool clip 은 5–67 초 (중앙값 8.8 초, 24–30 fps, 720p)
  → (1) 긴 clip 은 전 frame float tensor 가 수십 GB, (2) mode 'max' 는 window 수 (= 길이) 가 많을수록 커져 길이로 점수가 치우침. 그래서 clip 을
  **가운데 --center_sec (기본 4.0) 초를 --fps (기본 24) 로 다시 고른 96 frame** 만 decord 로 읽어 같은 scorer 에 넣음
  (Codex r2: 원 fps (24–30) 그대로면 window 수·시간 간격이 clip 마다 달라 mode 'max' 순위가 흔들림. 공식은 같은 길이·fps 의 생성 후보끼리만 비교
  → pool 비교를 위해 24 fps 96 frame 으로 고정 = window 21 개, 16 frame = 0.67 초; 다시 고르기 규칙 = vjepa_proxy.extract.resample_idx) (내 해석; VoE 원자료 (vjepa_proxy.extract pool 모드 가운데
  4 초) 와 같은 구간, 서버의 이전 OpenVid WMReward 측정 (db100 4 초 clip, 원 fps) 과 같은 꼴). 공식 BoN 은 같은 길이의 생성 후보끼리 비교함.
점수 부호: surprise = 1 − cos (예측, target) 의 window 최대 → 클수록 놀람 (물리적으로 덜 그럴듯). 공식 BoN = np.argmin(surprise).
  select wmreward 는 surprise 가 가장 낮은 frac 를 고름 (공식 선택 방향 그대로).
이어 하기: clip 마다 jsonl 한 줄 (끊긴 줄 무시), 같은 video_sha (원본 파일 전체 sha256; motive.common.content_sha) 이고 유한하면 건너뜀.
batch: --batch_size = 한 번에 decode 하는 clip 수 (scorer 는 공식처럼 clip 하나씩: 공식 함수는 batch 안 window loss 를 하나로 평균).
--num_gpus N: clip k → GPU k % N (common.multi_gpu; worker 마다 scores.s<i>of<N>.jsonl), 끝나면 부모가 merge (common.shard.merge_jsonl).
출력은 ROOT/workdir 아래만 (motive.outpath). 시험: env MOTIVE_WM_FACTORY="<module>:<함수>" (함수(device) → score_fn(video_tensor) → float).
"""
import argparse
import csv
import json
import math
import os
import sys
import time

from utils_local.common import multi_gpu as MG
from utils_local.common import shard as SH

CODE_VER = "2026-11-30b"


def read_pool(path):
    rows = list(csv.DictReader(open(path, newline="", encoding="utf-8")))
    if not rows or "id" not in rows[0] or "video" not in rows[0]:
        raise SystemExit(f"[wmreward_pool] {path}: id·video 열이 있는 목록이어야 함")
    ids = [r["id"] for r in rows]
    if len(set(ids)) != len(ids):
        raise SystemExit(f"[wmreward_pool] {path}: id 가 겹침")
    return rows


def clip_cond(a):
    return {"clip": f"center {a.center_sec} s resampled to {a.fps} fps (extract.resample_idx rule), {n_frames(a)} frames", "center_sec": a.center_sec,
            "fps": a.fps, "n_frames": n_frames(a), "code": "motive.wmreward_pool", "code_ver": CODE_VER}


def n_frames(a):
    return int(round(a.center_sec * a.fps))


def _sha(path):
    from utils_local.motive.common import content_sha
    return content_sha(path) if os.path.isfile(path) else None


def full_condition(a):
    """scorer 조건 = 이식판 condition (공식 commit·모델 sha256·scorer 설정) + 실제로 도는 source 의 sha256 (wmreward_bon.py·이 파일·공식 utils.py;
    미커밋 수정도 잡음, Codex r1) + clip 조건."""
    src = {"src_wmreward_pool": _sha(os.path.abspath(__file__))}
    if os.environ.get("MOTIVE_WM_FACTORY"):
        return {"factory": os.environ["MOTIVE_WM_FACTORY"], **src, **clip_cond(a)}
    from utils_local.physical_aware import wmreward_bon as WB
    src.update(src_wmreward_bon=_sha(os.path.abspath(WB.__file__)), src_official_utils=_sha(os.path.join(WB.WM_ROOT, "utils.py")))
    return {**WB.condition(WB.VITL_LOCAL, WB.WM_ROOT), **src, **clip_cond(a)}


def check_condition(a, cond):
    cp = os.path.join(os.path.dirname(os.path.abspath(a.out)), "condition.json")
    olds = [x for x in [a.out] + SH.part_paths(a.out) if os.path.isfile(x) and os.path.getsize(x) > 0]
    if not os.path.exists(cp) and olds:                         # 조건을 모르는 점수는 다시 쓰지 않음 (Codex r1)
        raise SystemExit(f"[wmreward_pool] {olds[:2]} 에 점수가 있는데 {cp} 가 없음 → 옛 파일을 옮긴 뒤 다시")
    if os.path.exists(cp):
        old = json.load(open(cp, encoding="utf-8"))
        if old != cond:
            raise SystemExit(f"[wmreward_pool] {cp} 의 조건이 다름 {({k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v})} → 섞지 않음 (다른 --out)")
    else:
        os.makedirs(os.path.dirname(os.path.abspath(cp)), exist_ok=True)
        tmp = f"{cp}.tmp.{os.getpid()}"
        json.dump(cond, open(tmp, "w", encoding="utf-8"), indent=1); os.replace(tmp, cp)


def center_idx(n, fps, center_sec):
    """가운데 center_sec 초의 frame index (extract.load_clip 의 pool 모드와 같은 자르기: need = round(sec·fps), 시작 = (n − need) // 2)."""
    need = int(round(center_sec * fps))
    if n < need or need < 1:
        raise RuntimeError(f"{n} frame < {center_sec} 초 ({fps} fps)")
    st = (n - need) // 2
    return list(range(st, st + need))


def clip_idx(n, src_fps, center_sec, fps):
    """가운데 center_sec 초 (center_idx) 를 fps 로 다시 고른 원본 frame index (vjepa_proxy.extract.resample_idx 와 같은 규칙: k 번째 = round(k·src/fps)).
    모든 clip 이 같은 frame 수 round(center_sec·fps) = 같은 window 수·시간 간격 (Codex r2). 수가 다르면 오류."""
    from utils_local.physical_aware.vjepa_proxy.extract import resample_idx
    c = center_idx(n, src_fps, center_sec)
    sel = [c[i] for i in resample_idx(len(c), src_fps, fps)]
    want = int(round(center_sec * fps))
    if len(sel) < want:
        raise RuntimeError(f"{len(sel)} frame < {want} ({src_fps} fps → {fps} fps)")
    return sel[:want]


def load_center(path, center_sec, fps=24.0):
    """→ (frames [T,H,W,3] uint8 numpy, src_fps). 필요한 frame 만 decode (가운데 center_sec 초를 fps 로 다시 고름)."""
    from decord import VideoReader
    vr = VideoReader(str(path))
    src = vr.get_avg_fps()
    if not src or src <= 0:
        raise RuntimeError(f"{path}: fps 를 못 읽음")
    return vr.get_batch(clip_idx(len(vr), src, center_sec, fps)).asnumpy(), float(src)


def make_scorer(device):
    """→ score_fn(video_tensor [1,C,T,H,W] in [-1,1]) → surprise (float). 공식 이식판 그대로 (시험은 env 로 바꿈)."""
    spec = os.environ.get("MOTIVE_WM_FACTORY", "")
    if spec:
        import importlib
        mod, fn = spec.split(":")
        return getattr(importlib.import_module(mod), fn)(device)
    from utils_local.physical_aware import wmreward_bon as WB
    wm, backbones, _ = WB.load_official()
    wm.set_deterministic(WB.SCORER["seed"])                  # wmreward_bon cmd_score·공식 main 과 같음
    models = WB.build_models(backbones, WB.VITL_LOCAL, device)
    return lambda vt: WB.surprise(wm, models, vt)


def trim_partial(path):
    """append 전에 개행 없이 끊긴 마지막 줄을 잘라 냄 (다음 정상 줄과 붙지 않게, Codex r1)."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return
    with open(path, "rb+") as f:
        data = f.read()
        if not data.endswith(b"\n"):
            f.seek(data.rfind(b"\n") + 1); f.truncate()


def check_paths(a):
    """출력과 파생 쓰기 경로 (shard 조각·log·condition·scores.csv) 의 realpath 가 workdir 아래, 출력 폴더 안 symlink 금지 (Codex r1)."""
    from utils_local.motive.outpath import check_no_links, check_out
    d = os.path.dirname(os.path.abspath(a.out))
    check_out(a.out, "wmreward_pool"); check_no_links(d, "wmreward_pool")
    for q in [os.path.join(d, x) for x in ("condition.json", "scores.csv", "log")] + \
            [SH.part_path(a.out, i, max(a.num_gpus, a.num_shards)) for i in range(max(a.num_gpus, a.num_shards))]:
        check_out(q, "wmreward_pool")


def check_min_seconds(pool_list, center_sec, tag):
    """pool 의 최소 길이 (옆 lists.json 의 args.min_seconds) ≥ center_sec 여야 함 (가운데 center_sec 초를 못 자르는 clip 이 없게, Codex r1)."""
    lj = os.path.join(os.path.dirname(os.path.abspath(pool_list)), "lists.json")
    if os.path.isfile(lj):
        ms = (json.load(open(lj, encoding="utf-8")).get("args") or {}).get("min_seconds")
        if ms is not None and float(ms) < center_sec:
            raise SystemExit(f"[{tag}] pool 의 min_seconds {ms} < center_sec {center_sec} → 짧은 clip 을 자를 수 없음 (lists 의 --min_seconds 를 키우거나 center_sec 를 줄임)")


def good(r, shas):
    return (isinstance(r.get("surprise"), float) and math.isfinite(r["surprise"]) and r.get("id") in shas and r.get("video_sha") == shas[r["id"]])


def run_shard(a, rows, shas):
    import torch
    from utils_local.common.progress import pbar
    from utils_local.physical_aware.wmreward_bon import frames_to_tensor   # 공식 rejection 경로의 tensor 변환 그대로
    mine = SH.shard_items(rows, a.shard_id, a.num_shards, block=a.batch_size)
    part = SH.part_path(a.out, a.shard_id, a.num_shards)
    trim_partial(part)
    done = {r["id"] for p in [a.out, part] + SH.part_paths(a.out) for r in SH.read_jsonl(p) if good(r, shas)}   # 다른 N 의 조각도 (Codex r1)
    todo = [r for r in mine if r["id"] not in done]
    print(f"[wmreward_pool] shard {a.shard_id}/{a.num_shards}: {len(mine)} clip, 남은 {len(todo)} → {part}", flush=True)
    if not todo:
        return 0
    cuda = a.device.startswith("cuda") and torch.cuda.is_available()
    if a.device.startswith("cuda:"):                           # 인덱스가 있을 때만 (Codex r2: 'cuda' 는 set_device 에서 ValueError)
        torch.cuda.set_device(torch.device(a.device))          # 공식 scorer 가 입력을 옮기는 기본 장치 = 모델 장치
    if a.device == "cpu" and torch.cuda.is_available() and not os.environ.get("MOTIVE_WM_FACTORY"):
        raise SystemExit("[wmreward_pool] GPU 가 보이는 곳에서 --device cpu 는 안 됨 (공식 scorer 가 입력을 CUDA 로 옮겨 장치가 어긋남)")
    score = make_scorer(a.device)
    bad = 0
    bar = SH.progress(len(mine), len(mine) - len(todo), f"wmreward_pool s{a.shard_id}", "clip")
    os.makedirs(os.path.dirname(os.path.abspath(part)), exist_ok=True)
    with open(part, "a", encoding="utf-8") as f:
        for s in range(0, len(todo), a.batch_size):
            chunk = todo[s:s + a.batch_size]
            loaded = []
            for r in chunk:                                       # batch = decode 묶음
                try:
                    loaded.append((r, *load_center(os.path.join(a.video_root, r["video"]), a.center_sec, a.fps)))
                except Exception as e:
                    print(f"[wmreward_pool] {r['id']}: 읽기 실패 {e!r}", flush=True); bad += 1; bar.update(1)
            for r, fr, fps in loaded:
                if cuda:
                    torch.cuda.reset_peak_memory_stats()
                t1 = time.time()
                try:
                    v = float(score(frames_to_tensor(list(fr))))
                except Exception as e:
                    print(f"[wmreward_pool] {r['id']}: 실패 {e!r}", flush=True); bad += 1; bar.update(1); continue
                if not math.isfinite(v):
                    print(f"[wmreward_pool] {r['id']}: surprise 가 유한하지 않음", flush=True); bad += 1; bar.update(1); continue
                rec = {"id": r["id"], "video": r["video"], "surprise": v, "one_minus_surprise": 1.0 - v, "n_frames": int(len(fr)), "src_fps": fps,
                       "video_sha": shas[r["id"]], "sec": round(time.time() - t1, 3),
                       "peak_vram_mib": round(torch.cuda.max_memory_allocated() / 2**20) if cuda else 0}
                f.write(json.dumps(rec) + "\n"); f.flush()
                bar.update(1)
    bar.close()
    if bad:
        print(f"[wmreward_pool] 실패 {bad} 개 (같은 명령으로 다시)", flush=True)
        return 1
    return 0


def merge(a, rows, shas):
    """shard 조각 + 본 파일 → scores.jsonl (목록 순서), 다 있으면 scores.csv (id, surprise). 빠지면 rc 3."""
    ids = [r["id"] for r in rows]
    miss = SH.merge_jsonl(a.out, a.num_gpus, ids, key="id", need=("surprise",), ok=lambda r: good(r, shas), remove_parts=False)
    if miss:
        print(f"[wmreward_pool] 끝나지 않은 clip {len(miss)}/{len(ids)} (예 {miss[:3]}) → 같은 명령으로 이어서", flush=True)
        return 3
    last = {}
    for r in SH.read_jsonl(a.out):
        if good(r, shas):
            last[r["id"]] = r
    p = os.path.join(os.path.dirname(os.path.abspath(a.out)), "scores.csv")
    tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(["id", "surprise", "video_sha"])
        w.writerows([[i, repr(last[i]["surprise"]), last[i]["video_sha"]] for i in ids])
    os.replace(tmp, p)
    print(f"[Done] wmreward_pool: {len(ids)} clip → {p}", flush=True)
    return 0


def parser():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pool_list", required=True); ap.add_argument("--video_root", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--center_sec", type=float, default=4.0); ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--fps", type=float, default=24.0, help="가운데 구간을 이 fps 로 다시 고름 (모든 clip 같은 frame 수; VoE 원자료와 같은 24)")
    ap.add_argument("--device", default="cuda")
    MG.add_args(ap); SH.add_shard_args(ap)
    return ap


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    a = parser().parse_args(argv)
    from utils_local.motive.outpath import check_out
    check_out(a.out, "wmreward_pool")
    if not a.out.endswith(".jsonl") or a.batch_size < 1 or a.center_sec <= 0:
        raise SystemExit("[wmreward_pool] --out 은 .jsonl, --batch_size ≥ 1, --center_sec > 0")
    SH.check_shard(a.shard_id, a.num_shards)
    check_paths(a)
    check_min_seconds(a.pool_list, a.center_sec, "wmreward_pool")
    rows = read_pool(a.pool_list)
    from utils_local.motive.common import content_sha, flush_sha_cache
    miss = [r["video"] for r in rows if not os.path.isfile(os.path.join(a.video_root, r["video"]))]
    if miss:
        raise SystemExit(f"[wmreward_pool] 영상 없음 {len(miss)} 개 (예 {miss[:3]})")
    shas = {r["id"]: content_sha(os.path.join(a.video_root, r["video"])) for r in rows}
    flush_sha_cache()
    check_condition(a, full_condition(a))                     # worker·수동 shard 도 모두 확인 (Codex r2)
    if a.num_gpus > 1:
        done_fn = lambda: sum(1 for p in [a.out] + SH.part_paths(a.out) for r in SH.read_jsonl(p) if good(r, shas))
        rc = MG.run_on_gpus("utils_local.motive.wmreward_pool", argv, a.num_gpus, os.path.join(os.path.dirname(os.path.abspath(a.out)), "log"),
                            done_fn=done_fn, total=len(rows), desc=f"wmreward_pool ×{a.num_gpus}gpu")
        return rc or merge(a, rows, shas)
    if a.num_shards > 1:
        from utils_local.motive.common import check_device
        check_device(a, "wmreward_pool")
        return run_shard(a, rows, shas)
    rc = run_shard(a, rows, shas)
    return rc or merge(a, rows, shas)


if __name__ == "__main__":
    sys.exit(main())
