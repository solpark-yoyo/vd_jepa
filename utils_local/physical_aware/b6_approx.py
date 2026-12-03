"""B6: approximate JEPA-SCORE (rSVD top-k, js_gd 의 jepa-guidance 가 쓰는 근사) 를 video 마다 잰다. batch·이어 하기.

  python -m utils_local.physical_aware.b6_approx --data_root datasets/IntPhys2/Main --list B6_list_Main.csv \
      --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out <dir> --T 8 --fps 4 --ks 3,8,16 --p 2 --q 1 --seed 0

근사 (rsvd_topk_score) 출처 — 이 폴더 밖 code 는 import 하지 않고 함수만 옮겨 옴:
  - past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py  DDIMWithJEPA.compute_jepa_gradient (사용자의 ICML26 jepa-guidance)
  - vd_pgml/ori_vd_pgml_0/utils_local/physical_prior/a5_jepa.py  rsvd_topk_score (위를 V-JEPA 2 video encoder 로 옮긴 판)
  순서: Ω ~ N(0, I) r = k + p 개 (입력 공간, 단위 norm) → Y = J Ω (Jv = finite difference, no_grad)
        → q 번 subspace iteration (Y ← J Jᵀ Y, QR) → Q → JᵀQ (autograd) → svdvals → S_k = Σ_{i≤k} log σ_i.
  바꾼 점 (score 만 필요): JᵀQ 를 create_graph 없이 구함 (값은 같음); Ω 는 video 마다 따로 seed (seed, video 이름) 를 둬서
  batch 구성·이어 하기와 무관하게 같은 값. eps_fd 기본 1e-3 = a5 의 V-JEPA 판 (js_gd 의 DINOv2 판은 1e-4).
정확한 JEPA-SCORE (B1, utils_local.jepa_score.measure) 와 같은 model 적재 (load_vjepa2: math SDPA, TF32 끔)·같은 frame 추출
  (videos.read_clip, center window)·같은 전처리 (processor).

출력 <out>/:
  condition.json            model·T·fps·window·p·q·seed·eps_fd·eps·전처리·batch_size (다른 조건으로 이어 쓰면 멈춤, exit 2)
                            batch_size: 저장된 근사 값이 batch 1 / 2 에서 video 당 S_3 최대 0.32 다름 (fp32 finite difference Jv 가
                            batch 별 kernel 반올림에 민감; B6 online) → 한 폴더 = 한 batch 크기. 그 전 폴더 (키 없음) 는 args.json 의 batch_size 로 채움.
  source.json               data_root·model_key·가중치 fingerprint (measure.check_source 와 같음; 다른 data·가중치면 멈춤, exit 2)
  k=<k>/scores.jsonl        video 마다 {"id", "score" (= S_k), "sigmas" [r], "k", "p", "q", "seed", "batch" (그 계산의 실제 video 수)}
                            (b2_pairs·b2_compare 가 읽는 꼴)
  k=<k>/timing.csv          video 마다 total_s (decode + 전처리 + 근사 계산/B), compute_s, peak_vram_mib, batch_size
  progress.json, args.json
다시 실행하면 k 마다 scores.jsonl 에 유한 score 가 있는 id 는 건너뜀 (끊긴 마지막 줄은 무시; score null 은 다시 잼).
exit 0 끝 (모든 id·k 에 유한 score), 3 불완전 (목록을 다 돌았지만 유한하지 않은 score 가 남음; progress.json "missing", 같은 명령으로 다시),
75 다른 GPU 작업에 양보, 2 거절 (다른 조건·source, 인자 범위), 그 외 오류.
"""
import argparse
import csv
import json
import math
import os
import signal
import sys
import time
import zlib

import torch

from utils_local.check import gpu_guard
from utils_local.jepa_score import videos
from utils_local.jepa_score import vjepa2_score as V
from utils_local.jepa_score.measure import check_source, end_with_newline, is_finite_score, read_jsonl, read_list, utc, write_json

PAUSED = 75
INCOMPLETE = 3
TIMING_COLS = ["id", "k", "total_s", "compute_s", "decode_s", "preprocess_s", "peak_vram_mib", "peak_vram_reserved_mib",
               "batch_size", "T", "device", "gpu", "finished_utc"]
COND_KEYS = ("T", "fps", "stride", "window", "p", "q", "seed", "eps_fd", "eps", "batch_size")


def seed_for(seed, name):
    """video 마다 Ω 의 seed: (seed, 이름) 만으로 정해짐 → batch 구성·순서·이어 하기와 무관."""
    return (int(seed) * 1000003 + zlib.crc32(name.encode())) % (2 ** 63 - 1)


def parse_ks(s):
    ks = sorted({int(x) for x in str(s).split(",") if x.strip()})
    if not ks or min(ks) < 1:
        raise ValueError(f"--ks: 1 이상 정수 목록이어야 함: {s}")
    return ks


def embed(model, x):
    return V.embed(model, x)  # [B, K] mean token embedding (B1 과 같은 f)


def rsvd_topk_score(model, x, k=3, p=2, q=1, gens=None, eps_fd=1e-3, eps=1e-8):
    """x: 정규화된 clip [B, T, 3, H, W] → (S_k [B] float64 CPU, sigmas [B, r] float32 CPU). score 만 (gradient 없음).
    a5_jepa.rsvd_topk_score (← js_gd compute_jepa_gradient) 와 같은 순서; 마지막 JᵀQ 만 create_graph 없이.
    gens: video 마다 torch.Generator (len B) — Ω 를 video 마다 따로 뽑음."""
    B = x.shape[0]
    x = x.detach().requires_grad_(True)
    with torch.enable_grad():
        f_base = embed(model, x)  # [B, K], graph 유지
    K = f_base.shape[1]
    if not 1 <= k <= K or p < 0 or q < 0:
        raise ValueError(f"rsvd_topk_score: 1 <= k <= K ({K}), p >= 0, q >= 0 이어야 함 (k={k}, p={p}, q={q})")
    r = min(k + p, K)  # 출력 차원 K 보다 많은 방향은 뜻이 없음 (k + p ≤ K 이면 예전과 같음)

    def Jv(v):  # finite difference, no_grad
        with torch.no_grad():
            return (embed(model, x.detach() + eps_fd * v) - f_base.detach()) / eps_fd

    def JTu(u):
        return torch.autograd.grad(f_base, x, grad_outputs=u, retain_graph=True)[0]

    shape = (r,) + tuple(x.shape[1:])
    if gens is None:
        om = torch.randn((B,) + shape, device=x.device, dtype=x.dtype)
    else:
        om = torch.stack([torch.randn(shape, device=x.device, dtype=x.dtype, generator=g) for g in gens])
    om = om / (om.reshape(B, r, -1).norm(dim=2).reshape((B, r) + (1,) * (x.ndim - 1)) + eps)
    Y = torch.stack([Jv(om[:, j]) for j in range(r)], dim=2)  # [B, K, r]
    del om
    for _ in range(q):
        Y = torch.stack([Jv(JTu(Y[:, :, j].detach())) for j in range(r)], dim=2)
        Y = torch.linalg.qr(Y.float(), mode="reduced")[0]
    Q = torch.linalg.qr(Y.float(), mode="reduced")[0].detach()
    JTQ = torch.stack([JTu(Q[:, :, j]) for j in range(r)], dim=1).reshape(B, r, -1)
    with torch.no_grad():
        try:
            s = torch.linalg.svdvals(JTQ.float())
        except RuntimeError:  # js_gd 처럼 CUDA SVD 실패 → CPU
            s = torch.linalg.svdvals(JTQ.float().cpu()).to(JTQ.device)
        S = torch.log(torch.clamp(s[:, :k], min=eps)).sum(dim=1)
    del f_base, JTQ, Y, Q
    return S.double().cpu(), s.float().cpu()


def check_condition(args):
    cond = {"model": os.path.basename(os.path.normpath(args.model_key)), **{k: getattr(args, k) for k in COND_KEYS},
            "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"}
    path = os.path.join(args.out, "condition.json")
    if os.path.exists(path):
        old = json.load(open(path))
        if "batch_size" not in old:  # batch_size 를 조건에 넣기 (2026-11-17) 전 폴더: 그때 args.json 의 batch_size
            ap_ = os.path.join(args.out, "args.json")
            try:
                prev = json.load(open(ap_)).get("batch_size")
            except (OSError, json.JSONDecodeError):
                prev = None
            if prev is None:
                return {"batch_size": (None, args.batch_size)}
            old = {**old, "batch_size": prev}
            if all(old.get(k) == v for k, v in cond.items()):
                write_json(path, old)  # 같은 조건 → 키를 채워 둠
        return {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v}
    write_json(path, cond)
    return {}


def check_args(a):
    """수치 인자 범위 → 오류 문자열 목록 (빈 목록 = 괜찮음)."""
    bad = []
    if a.batch_size < 1:
        bad.append(f"--batch_size {a.batch_size} < 1")
    if a.p < 0:
        bad.append(f"--p {a.p} < 0")
    if a.q < 0:
        bad.append(f"--q {a.q} < 0")
    if not (a.eps_fd > 0 and math.isfinite(a.eps_fd)):
        bad.append(f"--eps_fd {a.eps_fd} 는 양수")
    if not (a.eps > 0 and math.isfinite(a.eps)):
        bad.append(f"--eps {a.eps} 는 양수")
    if a.limit < 0:
        bad.append(f"--limit {a.limit} < 0")
    if a.T < 1:
        bad.append(f"--T {a.T} < 1")
    if a.stride < 0:
        bad.append(f"--stride {a.stride} < 0")
    if a.stride == 0 and not (a.fps > 0 and math.isfinite(a.fps)):
        bad.append(f"--fps {a.fps} 는 양의 유한값 (stride 0 일 때)")
    return bad


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_root", required=True); ap.add_argument("--list", required=True, help="csv 'video' 열 (data_root 아래)")
    ap.add_argument("--model_key", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--stride", type=int, default=0); ap.add_argument("--window", default="center", choices=["center", "start"])
    ap.add_argument("--ks", default="3,8,16", help="top-k 목록 (k 마다 r = k + p 로 따로 근사)")
    ap.add_argument("--p", type=int, default=2, help="oversampling"); ap.add_argument("--q", type=int, default=1, help="subspace iteration 수")
    ap.add_argument("--seed", type=int, default=0); ap.add_argument("--eps_fd", type=float, default=1e-3)
    ap.add_argument("--eps", type=float, default=1e-8, help="log 전 σ 하한 (js_gd 와 같음)")
    ap.add_argument("--batch_size", type=int, default=1); ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--yield_gpu", type=int, default=0,
                                                                 help="1 = batch 사이에 다른 compute process 가 보이면 exit 75")
    a = ap.parse_args(argv)
    a.ks = parse_ks(a.ks)
    if a.T != 1 and a.T % 2:
        ap.error("--T 는 짝수 (tubelet 2) 또는 1")
    bad = check_args(a)
    if bad:
        ap.error("; ".join(bad))
    return a


def main(argv=None):
    a = parse(argv)
    if not os.path.isdir(a.data_root):
        print(f"Error: --data_root {a.data_root} 가 폴더가 아님", flush=True)
        return 2
    os.makedirs(a.out, exist_ok=True)
    diff = check_condition(a)
    if diff:
        print(f"Error: {a.out} 는 다른 조건의 결과 (그곳, 여기): {diff}. 다른 --out 을 쓸 것.", flush=True)
        return 2
    diff = check_source(a)  # args.json 을 쓰기 전에 (옛 폴더는 그 args.json 의 data_root·model_key 와 비교)
    if diff:
        print(f"Error: {a.out} 는 다른 data_root·가중치의 결과 (그곳, 여기): {diff}. 다른 --out 을 쓸 것.", flush=True)
        return 2
    write_json(os.path.join(a.out, "args.json"), {**vars(a), "torch": torch.__version__, "started_utc": utc()})
    names = read_list(a.list)
    if a.limit:
        names = names[:a.limit]
    paths = {k: (os.path.join(a.out, f"k={k}", "scores.jsonl"), os.path.join(a.out, f"k={k}", "timing.csv")) for k in a.ks}
    done = {}
    for k, (sp, _) in paths.items():
        os.makedirs(os.path.dirname(sp), exist_ok=True)
        done[k] = {r["id"] for r in read_jsonl(sp) if is_finite_score(r.get("score"))} if os.path.exists(sp) else set()   # score null = 다시
    todo = [n for n in names if any(n not in done[k] for k in a.ks)]
    print(f"[b6] ks {a.ks}: {len(names) - len(todo)} video 끝남, {len(todo)} 남음 -> {a.out}", flush=True)
    prog_path = os.path.join(a.out, "progress.json")
    state = {"status": "running", "pid": os.getpid(), "total": len(names), "done": len(names) - len(todo), "updated_utc": utc()}

    def progress(**kw):
        state.update(kw, updated_utc=utc()); write_json(prog_path, state)

    if not todo:
        progress(status="completed", missing=[]); return 0
    device = torch.device(a.device); cuda = device.type == "cuda"
    if cuda and a.yield_gpu and gpu_guard.other_compute_pids():
        progress(status="paused", message="다른 compute process"); return PAUSED
    progress()

    def on_term(signum, frame):
        raise SystemExit(128 + signum)
    old = signal.signal(signal.SIGTERM, on_term)
    try:
        model = V.load_vjepa2(a.model_key, device)
        proc = V.load_processor(a.model_key)
        gpu_name = torch.cuda.get_device_name(device) if cuda else "cpu"
        files = {}
        for k, (sp, tp) in paths.items():
            end_with_newline(sp); end_with_newline(tp)
            new = not os.path.exists(tp) or os.path.getsize(tp) == 0
            fs, ft = open(sp, "a"), open(tp, "a", newline="")
            tw = csv.DictWriter(ft, fieldnames=TIMING_COLS)
            if new:
                tw.writeheader(); ft.flush()
            files[k] = (fs, ft, tw)
        # batch = 목록 순서의 고정 묶음 (names[s:s+B]) — 이어 하기에서도 같은 묶음으로 계산해 batch 구성이 값에 주는 영향을 없앰
        #   (근사 값이 batch 구성에 민감: B6 online batch 1 대 2 에서 S_3 최대 0.32 차). 남은 id 가 있는 묶음만 돌고, 끝난 id 는 다시
        #   계산하되 기록하지 않음 (2026-11-17 Codex r2).
        chunks = [names[s:s + a.batch_size] for s in range(0, len(names), a.batch_size)]
        chunks = [c for c in chunks if any(n not in done[k] for n in c for k in a.ks)]
        for ci, chunk in enumerate(chunks):
            if cuda and a.yield_gpu and ci > 0:
                others = gpu_guard.other_compute_pids()
                if others:
                    print(f"[b6] 다른 compute process (pid {others}) → 양보", flush=True)
                    progress(status="paused", message=f"다른 compute process {others}"); return PAUSED
            ids, clips, metas = [], [], []
            for name in chunk:
                t0 = time.perf_counter()
                frames, meta = videos.read_clip(os.path.join(a.data_root, name), a.T, a.fps, a.stride, a.window)
                t1 = time.perf_counter()
                x1 = V.preprocess(proc, frames)
                meta.update(decode_s=t1 - t0, preprocess_s=time.perf_counter() - t1)
                ids.append(name); clips.append(x1); metas.append(meta)
            x = torch.stack(clips).to(device); del clips
            for k in a.ks:
                sel = [i for i, n in enumerate(ids) if n not in done[k]]   # 기록할 것
                if not sel:
                    continue
                xs = x   # 묶음 전체로 계산
                gens = []
                for i in range(len(ids)):
                    g = torch.Generator(device=device); g.manual_seed(seed_for(a.seed, ids[i])); gens.append(g)
                if cuda:
                    torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                t0 = time.perf_counter()
                S, sig = rsvd_topk_score(model, xs, k=k, p=a.p, q=a.q, gens=gens, eps_fd=a.eps_fd, eps=a.eps)
                if cuda:
                    torch.cuda.synchronize()
                comp = time.perf_counter() - t0
                peak = torch.cuda.max_memory_allocated(device) / (1 << 20) if cuda else 0.0
                peak_r = torch.cuda.max_memory_reserved(device) / (1 << 20) if cuda else 0.0
                fs, ft, tw = files[k]
                now = utc()
                nb = len(ids)
                for i in sel:
                    m = metas[i]; v = float(S[i]); fin = math.isfinite(v)
                    tot = m["decode_s"] + m["preprocess_s"] + comp / nb
                    tw.writerow({"id": ids[i], "k": k, "total_s": f"{tot:.3f}", "compute_s": f"{comp / nb:.3f}",
                                 "decode_s": f"{m['decode_s']:.3f}", "preprocess_s": f"{m['preprocess_s']:.3f}",
                                 "peak_vram_mib": f"{peak:.0f}", "peak_vram_reserved_mib": f"{peak_r:.0f}",
                                 "batch_size": nb, "T": a.T, "device": str(device), "gpu": gpu_name, "finished_utc": now})
                    ft.flush()
                    fs.write(json.dumps({"id": ids[i], "score": v if fin else None, "sigmas": [float(t) for t in sig[i]],
                                         "k": k, "p": a.p, "q": a.q, "seed": a.seed, "eps_fd": a.eps_fd, "batch": nb,
                                         "frames": m["frames"]}) + "\n")
                    fs.flush(); os.fsync(fs.fileno())
                    if fin:  # 유한하지 않은 score 는 끝난 것이 아님 (다음 실행이 다시 잼)
                        done[k].add(ids[i])
                    print(f"[b6] k={k} {ids[i]} S_k {v:.3f} {tot:.2f} s peak {peak:.0f} MiB", flush=True)
            del x
            progress(done=sum(all(n in done[k] for k in a.ks) for n in names), last_id=ids[-1])
        missing = [n for n in names if any(n not in done[k] for k in a.ks)]
        if missing:
            msg = f"{len(missing)} / {len(names)} video 에 유한하지 않은 근사 score 가 남음 (같은 명령으로 다시)"
            print(f"[b6] 불완전: {msg}: {missing[:5]}", flush=True)
            progress(status="incomplete", done=len(names) - len(missing), missing=missing[:50], message=msg)
            return INCOMPLETE
        progress(status="completed", done=len(names), missing=[])
        print(f"[Done] b6 approx -> {a.out}", flush=True)
        return 0
    except (KeyboardInterrupt, SystemExit) as e:
        progress(status="stopped", message=f"{type(e).__name__} {e}".strip()); raise
    except BaseException as e:
        progress(status="failed", message=f"{type(e).__name__}: {e}"[:300]); raise
    finally:
        signal.signal(signal.SIGTERM, old)


if __name__ == "__main__":
    sys.exit(main())
