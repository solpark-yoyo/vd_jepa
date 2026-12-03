"""B10: 근사 VJS 개선 — js_gd 근사 (rSVD top-k) 를 k·p·q·eps_fd 만 바꾼 arm 들로 video 마다 잰다. batch·이어 하기.

  python -m utils_local.physical_aware.b10_approx --data_root datasets/IntPhys2/Main --list B6_list_Main.csv \
      --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --record_dir workdir/online/physical_aware/B10/record \
      --arms js_k3_p2_q2_fd1e-4,js_k16_p2_q2_fd1e-4 --T 8 --fps 4 --seed 0 --batch_size 2

범위 (사용자 지정 2026-11-17): js_gd 의 근사 방법만. 계산은 b6_approx.rsvd_topk_score 를 그대로 부름 (B6·B7 과 같은 code; 이 파일은
  arm 목록·기록·이어 하기만). 원본: past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py DDIMWithJEPA.compute_jepa_gradient
  (기본 k=3 p=2 q=2 eps_fd=1e-4; flow sampler·shell 은 k=9). js_gd 와 남는 차이: backbone (V-JEPA 2 patch 평균, video), Ω 를 video 마다
  seed (seed, video 이름) 로 뽑음 (B7 과 같은 Ω → arm 끼리·B7 과 짝 비교), SVD 실패 때 Ω 다시 뽑기 없음 (CPU 로 다시만).
arm 이름 = js_k<k>_p<p>_q<q>_fd<eps_fd>  (예 js_k3_p2_q2_fd1e-4 = js_gd 기본; 기본 목록 = JS_ARMS). 이 꼴이 아닌 이름 (js_gd 밖 추정기) 은 거부.

출력 <record_dir>/<arm>/:
  condition.json   model (이름·경로·config·가중치 fingerprint)·data_root·목록 sha·T·fps·window·preprocess·seed·arm (k·p·q·eps_fd·eps)
                   — 다른 조건으로 이어 쓰면 섞지 않고 멈춤 (exit 2)
  scores.jsonl     video 마다 {"id", "arm", "score" (= S_k = Σ_{i≤k} log σ_i), "sigmas" [r], "k", "p", "q", "eps_fd", "seed", "frames"}
  timing.csv       video 마다 total_s (decode + 전처리 + 계산/B), compute_s, peak_vram_mib, batch_size
  grad_timing.csv  (--grad_n > 0) 목록 앞 n video 의 ∂S_k/∂x (jepa_grad.rsvd_topk_grad, envelope; batch 1) 시간·VRAM·|grad|
<record_dir>/progress.json (arm 별 done/total, status: running / completed / paused / stopped (= 중단) / failed)
다시 실행하면 arm 마다 scores.jsonl 의 유한 score·grad_timing.csv 의 칸이 다 찬 줄의 id 는 건너뜀. newline 없이 잘린 마지막 줄은
  append 전에 <file>.partial_<시각> 로 떼어 냄 (b7_report.repair_tail). 비유한 score (gradient 의 S·|grad| 포함) 는
  scores.jsonl·grad_timing.csv 에 쓰지 않고 <arm>/nonfinite.jsonl 에 남긴 뒤 exit 1 (다음 실행에서 다시 잼).
exit 0 끝, 1 비유한 score·오류, 2 조건 다름, 75 다른 GPU 작업에 양보. arm 순서 = --arms 순서 (우선순위).
"""
import argparse
import csv
import hashlib
import json
import math
import os
import re
import signal
import sys
import time

import torch

from utils_local.check import gpu_guard
from utils_local.jepa_score import videos
from utils_local.jepa_score import vjepa2_score as V
from utils_local.jepa_score.measure import read_jsonl, read_list, utc, write_json
from utils_local.physical_aware.b6_approx import rsvd_topk_score, seed_for
from utils_local.physical_aware.b7_report import fin, repair_tail

PAUSED = 75
TIMING_COLS = ["id", "arm", "total_s", "compute_s", "decode_s", "preprocess_s", "peak_vram_mib", "peak_vram_reserved_mib",
               "batch_size", "T", "device", "gpu", "finished_utc"]
GRAD_COLS = ["id", "arm", "grad_s", "peak_vram_mib", "score", "grad_norm", "grad_absmax", "T", "device", "finished_utc"]
ARM_RE = re.compile(r"^js_k(\d+)_p(\d+)_q(\d+)_fd([0-9.eE+-]+)$")
# js_gd 범위의 arm (사용자 지정: k·p·q 는 js_gd 가 쓰는 값·그 근처, Jv 는 js_gd 의 finite difference). 우선순위 순.
JS_ARMS = ["js_k3_p2_q2_fd1e-4",   # js_gd 기본 (latent_sdxl·latent_diffusion·ADM·FLUX: k 3, p 2, q 2, eps_fd 1e-4)
           "js_k9_p2_q2_fd1e-4",   # js_gd flow sampler·shell 기본 k 9
           "js_k3_p2_q4_fd1e-4",   # power iteration 을 늘림
           "js_k16_p2_q2_fd1e-4", "js_k32_p2_q2_fd1e-4", "js_k64_p2_q2_fd1e-4"]   # k 를 키움 (q 는 js_gd 기본)
# B7 의 k=3 q=1 eps_fd 1e-3 (= b7_k3_q1_eps1e-3) 은 새로 재지 않고 b10_report 가 B7 점수를 그대로 읽음.
# 선택 (지금 없음, 2026-11-17 지시): ADM 판의 정확 JVP (FD 대신), js_gd 의 SVD 실패 시 Ω 다시 뽑기 (최대 3 번).
COND_KEYS = ("T", "fps", "stride", "window", "seed", "eps")
EPS = 1e-8   # log 전 σ 하한 (js_gd 와 같음); b10_report 의 정확 top-k 기준선도 이 값


def parse_arm(name):
    """'js_k3_p2_q2_fd1e-4' → {"k": 3, "p": 2, "q": 2, "eps_fd": 1e-4}. js_gd 꼴이 아니면 ValueError."""
    m = ARM_RE.match(name.strip())
    if not m:
        raise ValueError(f"arm 이름은 js_k<k>_p<p>_q<q>_fd<eps_fd> (js_gd rSVD top-k 만): {name}")
    k, p, q, fd = int(m.group(1)), int(m.group(2)), int(m.group(3)), float(m.group(4))
    if k < 1 or p < 0 or q < 0 or not fd > 0:
        raise ValueError(f"k ≥ 1, p ≥ 0, q ≥ 0, eps_fd > 0 이어야 함: {name}")
    return {"k": k, "p": p, "q": q, "eps_fd": fd}


def parse_arms(s):
    names = [x.strip() for x in str(s).split(",") if x.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"--arms: 비었거나 겹침: {s}")
    for n in names:
        parse_arm(n)
    return names


def passes(k, p, q):
    """V-JEPA 호출 수 (forward 또는 VJP): Ω 열 r 개 FD forward + q 번 (VJP + FD forward) × r + 마지막 JᵀQ VJP r 개 = 2 r (1 + q)."""
    return 2 * (k + p) * (1 + q)


def rel(path):
    """ROOT (실행 위치) 아래면 상대 경로, 아니면 절대 경로 (폴더 이름 ori_vd_jepa_<N> 에 묶이지 않게)."""
    ap_ = os.path.abspath(path)
    r = os.path.relpath(ap_)
    return ap_ if r.startswith("..") else r


def file_sha(path, head=1 << 20):
    """작은 파일은 전체 sha256, 큰 파일 (가중치) 은 크기 + 앞·뒤 1 MiB 의 sha256 (빠른 fingerprint)."""
    h = hashlib.sha256()
    n = os.path.getsize(path)
    with open(path, "rb") as f:
        if n <= 4 * head:
            h.update(f.read())
        else:
            h.update(str(n).encode()); h.update(f.read(head)); f.seek(n - head); h.update(f.read(head))
    return h.hexdigest()[:16]


def model_fingerprint(model_key):
    """checkpoint 폴더의 config·전처리 config·가중치 fingerprint. 없으면 'missing'."""
    out = {}
    for fn in ("config.json", "video_preprocessor_config.json", "model.safetensors"):
        p = os.path.join(model_key, fn)
        out[fn] = file_sha(p) if os.path.isfile(p) else "missing"
    return out


def list_sha(names):
    return hashlib.sha256("\n".join(names).encode()).hexdigest()[:16]


def check_condition(a, arm, d, names):
    """이어 쓰기 조건: model (경로 + fingerprint)·data_root·목록 (순서 있는 id 의 sha)·T·fps·…·arm. 다르면 {key: (그곳, 여기)}."""
    cond = {"model": os.path.basename(os.path.normpath(a.model_key)), "model_key": rel(a.model_key),
            "model_fingerprint": model_fingerprint(a.model_key), "data_root": rel(a.data_root), "list_sha": list_sha(names),
            "n_list": len(names), **{k: getattr(a, k) for k in COND_KEYS},
            "arm": arm, **parse_arm(arm), "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}",
            "method": "b6_approx.rsvd_topk_score (js_gd compute_jepa_gradient 순서)"}
    path = os.path.join(d, "condition.json")
    if os.path.exists(path):
        old = json.load(open(path))
        return {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v}
    write_json(path, cond)
    return {}


def grad_row_ok(r):
    """grad_timing.csv 의 한 줄이 끝난 것인가: 모든 칸이 차 있고 시간·VRAM·S·|grad| 가 유한."""
    if not all(r.get(c) not in (None, "") for c in GRAD_COLS):
        return False
    try:
        return all(math.isfinite(float(r[c])) for c in ("grad_s", "peak_vram_mib", "score", "grad_norm", "grad_absmax"))
    except (TypeError, ValueError):
        return False


def read_done_csv(path):
    """끝난 id = grad_row_ok 인 줄만 (끊긴 줄·빈 칸·비유한 값은 끝나지 않은 것 → 다시 잼)."""
    if not os.path.exists(path):
        return set()
    with open(path, newline="") as f:
        return {r["id"] for r in csv.DictReader(f) if grad_row_ok(r)}


def read_done_scores(path):
    """끝난 id = score 가 유한한 줄만 (null·nan·끊긴 줄은 다시 잼)."""
    return {r["id"] for r in read_jsonl(path) if fin(r.get("score"))} if os.path.exists(path) else set()


def load_model(model_key, device):
    """V-JEPA 2 (B1·B6 과 같은 적재: math SDPA, TF32 끔) 와 전처리. 시험은 이 함수를 바꿔 끼움."""
    return V.load_vjepa2(model_key, device), V.load_processor(model_key)


def read_clip(data_root, name, T, fps, stride, window):
    return videos.read_clip(os.path.join(data_root, name), T, fps, stride, window)


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True); ap.add_argument("--list", required=True, help="csv 'video' 열 (data_root 아래)")
    ap.add_argument("--model_key", required=True); ap.add_argument("--record_dir", required=True, help="arm 마다 <record_dir>/<arm>/")
    ap.add_argument("--arms", default=",".join(JS_ARMS), help="쉼표 목록, 앞부터 (우선순위). js_k<k>_p<p>_q<q>_fd<eps_fd>")
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--stride", type=int, default=0); ap.add_argument("--window", default="center", choices=["center", "start"])
    ap.add_argument("--seed", type=int, default=0, help="Ω seed = seed_for(seed, video 이름) (B7 과 같음)")
    ap.add_argument("--eps", type=float, default=EPS, help="log 전 σ 하한 (js_gd 와 같음)")
    ap.add_argument("--batch_size", type=int, default=2, help="한 번에 계산할 video 수")
    ap.add_argument("--grad_n", type=int, default=0, help="> 0: 목록 앞 n video 의 gradient (rsvd_topk_grad) 시간·VRAM 도 잼 (batch 1)")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--device", default="cuda")
    ap.add_argument("--yield_gpu", type=int, default=0, help="1 = batch 사이에 다른 compute process 가 보이면 exit 75")
    a = ap.parse_args(argv)
    try:
        a.arms = parse_arms(a.arms)
    except ValueError as e:
        ap.error(str(e))
    if a.T != 1 and a.T % 2:
        ap.error("--T 는 짝수 (tubelet 2) 또는 1")
    if a.batch_size < 1:
        ap.error("--batch_size ≥ 1")
    return a


def main(argv=None):
    a = parse(argv)
    os.makedirs(a.record_dir, exist_ok=True)
    names = read_list(a.list)
    if a.limit:
        names = names[:a.limit]
    dirs = {arm: os.path.join(a.record_dir, arm) for arm in a.arms}
    full_names = read_list(a.list)   # 조건의 목록 sha 는 --limit 과 무관하게 목록 전체로
    for arm, d in dirs.items():
        os.makedirs(d, exist_ok=True)
        diff = check_condition(a, arm, d, full_names)
        if diff:
            print(f"Error: {d} 는 다른 조건의 결과 (그곳, 여기): {diff}. 섞지 않고 멈춤.", flush=True)
            return 2
    write_json(os.path.join(a.record_dir, "args.json"), {**vars(a), "torch": torch.__version__, "started_utc": utc()})
    sp = {arm: os.path.join(d, "scores.jsonl") for arm, d in dirs.items()}
    done = {arm: read_done_scores(sp[arm]) for arm in a.arms}
    gdone = {arm: read_done_csv(os.path.join(d, "grad_timing.csv")) for arm, d in dirs.items()}
    gwant = names[:a.grad_n] if a.grad_n > 0 else []
    todo = {arm: [n for n in names if n not in done[arm]] for arm in a.arms}
    gtodo = {arm: [n for n in gwant if n not in gdone[arm]] for arm in a.arms}
    for arm in a.arms:
        print(f"[b10] {arm}: {len(names) - len(todo[arm])} video 끝남, {len(todo[arm])} 남음; gradient {len(gtodo[arm])} 남음", flush=True)
    prog_path = os.path.join(a.record_dir, "progress.json")
    state = {"status": "running", "pid": os.getpid(), "total": len(names), "arms": {arm: {"done": len(names) - len(todo[arm])}
             for arm in a.arms}, "updated_utc": utc()}

    def progress(**kw):
        state.update(kw, updated_utc=utc()); write_json(prog_path, state)

    if not any(todo.values()) and not any(gtodo.values()):
        progress(status="completed"); return 0
    device = torch.device(a.device); cuda = device.type == "cuda"
    if cuda and a.yield_gpu and gpu_guard.other_compute_pids():
        progress(status="paused", message="다른 compute process"); return PAUSED
    progress()

    def on_term(signum, frame):
        raise SystemExit(128 + signum)
    old = signal.signal(signal.SIGTERM, on_term)
    try:
        model, proc = load_model(a.model_key, device)
        gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
        first = True
        n_bad = 0
        for arm in a.arms:   # arm 우선 (앞 arm 이 끝나야 다음 arm) — 시간 상한에 걸려도 우선순위 높은 arm 부터 남음
            cfg = parse_arm(arm)
            tp = os.path.join(dirs[arm], "timing.csv")
            repair_tail(sp[arm]); repair_tail(tp)   # 끊겨 newline 없이 잘린 마지막 줄은 <file>.partial_<시각> 로 떼어 냄
            new = not os.path.exists(tp) or os.path.getsize(tp) == 0
            with open(sp[arm], "a") as fs, open(tp, "a", newline="") as ft:
                tw = csv.DictWriter(ft, fieldnames=TIMING_COLS)
                if new:
                    tw.writeheader(); ft.flush()
                L = todo[arm]
                for s in range(0, len(L), a.batch_size):
                    if cuda and a.yield_gpu and not first:
                        others = gpu_guard.other_compute_pids()
                        if others:
                            print(f"[b10] 다른 compute process (pid {others}) → 양보", flush=True)
                            progress(status="paused", message=f"다른 compute process {others}"); return PAUSED
                    first = False
                    ids, clips, metas = [], [], []
                    for name in L[s:s + a.batch_size]:
                        t0 = time.perf_counter()
                        frames, meta = read_clip(a.data_root, name, a.T, a.fps, a.stride, a.window)
                        t1 = time.perf_counter()
                        x1 = V.preprocess(proc, frames)
                        meta.update(decode_s=t1 - t0, preprocess_s=time.perf_counter() - t1)
                        ids.append(name); clips.append(x1); metas.append(meta)
                    x = torch.stack(clips).to(device); del clips
                    gens = []
                    for n in ids:
                        g = torch.Generator(device=device); g.manual_seed(seed_for(a.seed, n)); gens.append(g)
                    if cuda:
                        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter()
                    S, sig = rsvd_topk_score(model, x, k=cfg["k"], p=cfg["p"], q=cfg["q"], gens=gens, eps_fd=cfg["eps_fd"], eps=a.eps)
                    if cuda:
                        torch.cuda.synchronize()
                    comp = time.perf_counter() - t0
                    peak = torch.cuda.max_memory_allocated(device) / (1 << 20) if cuda else 0.0
                    peak_r = torch.cuda.max_memory_reserved(device) / (1 << 20) if cuda else 0.0
                    now = utc()
                    for j, n in enumerate(ids):
                        m = metas[j]; v = float(S[j])
                        if not math.isfinite(v):   # 끝난 것으로 치지 않음: scores.jsonl 에 안 쓰고 nonfinite.jsonl 에 남김 → 다음 실행에서 다시
                            n_bad += 1
                            with open(os.path.join(dirs[arm], "nonfinite.jsonl"), "a") as fb:
                                fb.write(json.dumps({"id": n, "arm": arm, "score": repr(v), "finished_utc": now}) + "\n")
                            print(f"[b10] {arm} {n} 비유한 S ({v}) → 기록 안 함 (다시 실행하면 다시 잼)", flush=True)
                            continue
                        tot = m["decode_s"] + m["preprocess_s"] + comp / len(ids)
                        tw.writerow({"id": n, "arm": arm, "total_s": f"{tot:.3f}", "compute_s": f"{comp / len(ids):.3f}",
                                     "decode_s": f"{m['decode_s']:.3f}", "preprocess_s": f"{m['preprocess_s']:.3f}",
                                     "peak_vram_mib": f"{peak:.0f}", "peak_vram_reserved_mib": f"{peak_r:.0f}",
                                     "batch_size": len(ids), "T": a.T, "device": str(device), "gpu": gpu_name, "finished_utc": now})
                        ft.flush()
                        fs.write(json.dumps({"id": n, "arm": arm, "score": v, "sigmas": [float(t) for t in sig[j]],
                                             **cfg, "seed": a.seed, "frames": m.get("frames")}) + "\n")
                        fs.flush(); os.fsync(fs.fileno())
                        print(f"[b10] {arm} {n} S {v:.3f} {tot:.2f} s peak {peak:.0f} MiB", flush=True)
                    del x
                    state["arms"][arm]["done"] += len(ids)
                    progress(last_id=ids[-1], arm=arm)
            if gtodo[arm]:
                n_bad += grad_times(a, arm, cfg, model, proc, device, gtodo[arm], dirs[arm])
        if n_bad:
            progress(status="failed", message=f"비유한 score {n_bad} 개 (기록 안 함; <arm>/nonfinite.jsonl)")
            print(f"Error: 비유한 score {n_bad} 개 — 기록하지 않음 (같은 명령으로 다시 재거나 원인 확인)", flush=True)
            return 1
        progress(status="completed")
        print(f"[Done] b10 approx -> {a.record_dir}", flush=True)
        return 0
    except (KeyboardInterrupt, SystemExit) as e:   # kill·Ctrl-C = 중단 (실패 아님): 끝난 video 는 남고 같은 명령으로 이어서
        progress(status="stopped", message=f"중단: {type(e).__name__} {e}".strip()); raise
    except BaseException as e:
        progress(status="failed", message=f"{type(e).__name__}: {e}"[:300]); raise
    finally:
        signal.signal(signal.SIGTERM, old)


def grad_times(a, arm, cfg, model, proc, device, names, d):
    """학습 loss 로 쓸 때의 비용: ∂S_k/∂x (jepa_grad.rsvd_topk_grad = js_gd 와 같은 envelope gradient, Q 고정) 을 video 하나씩."""
    from utils_local.jepa_reward.jepa_grad import rsvd_topk_grad
    cuda = device.type == "cuda"
    n_bad = 0
    path = os.path.join(d, "grad_timing.csv")
    repair_tail(path)
    new = not os.path.exists(path) or os.path.getsize(path) == 0
    with open(path, "a", newline="") as f:
        w = csv.DictWriter(f, fieldnames=GRAD_COLS)
        if new:
            w.writeheader(); f.flush()
        for n in names:
            frames, _ = read_clip(a.data_root, n, a.T, a.fps, a.stride, a.window)
            x = V.preprocess(proc, frames)[None].to(device)
            g = torch.Generator(device=device); g.manual_seed(seed_for(a.seed, n))
            if cuda:
                torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
            t0 = time.perf_counter()
            S, grad, _ = rsvd_topk_grad(model, x, k=cfg["k"], p=cfg["p"], q=cfg["q"], gen=g, eps_fd=cfg["eps_fd"], eps=a.eps)
            if cuda:
                torch.cuda.synchronize()
            dt = time.perf_counter() - t0
            peak = torch.cuda.max_memory_allocated(device) / (1 << 20) if cuda else 0.0
            sv, gn, gm = float(S[0]), float(grad.norm()), float(grad.abs().max())
            if not (math.isfinite(sv) and math.isfinite(gn) and math.isfinite(gm)):   # 끝난 것으로 쓰지 않음 → 다음 실행에서 다시
                with open(os.path.join(d, "nonfinite.jsonl"), "a") as fb:
                    fb.write(json.dumps({"id": n, "arm": arm, "what": "grad", "score": repr(sv), "grad_norm": repr(gn),
                                         "finished_utc": utc()}) + "\n")
                print(f"[b10] {arm} grad {n} 비유한 (S {sv}, |grad| {gn}) → 기록 안 함", flush=True)
                n_bad += 1
                del x, grad
                continue
            w.writerow({"id": n, "arm": arm, "grad_s": f"{dt:.3f}", "peak_vram_mib": f"{peak:.0f}", "score": f"{sv:.6f}",
                        "grad_norm": f"{gn:.6g}", "grad_absmax": f"{gm:.6g}", "T": a.T,
                        "device": str(device), "finished_utc": utc()})
            f.flush(); os.fsync(f.fileno())
            print(f"[b10] {arm} grad {n} {dt:.2f} s peak {peak:.0f} MiB", flush=True)
            del x, grad
    return n_bad


if __name__ == "__main__":
    sys.exit(main())
