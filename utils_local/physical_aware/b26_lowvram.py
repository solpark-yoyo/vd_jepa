"""B26: VJS 저VRAM 근사 (아이디어 설계). 정확 VJS (jepa_score/vjepa2_score.jepa_score: J = ∂(token 평균 embedding)/∂x 전체 → σ → Σ log σ) 의
계산은 그대로 두고, 정밀도 (model fp32 → bf16)·입력 해상도 (model 에 넣는 frame 을 r×r 로 줄임 → token 수·J 열 수가 줆)·jac chunk
(한 번의 vectorized backward 에 넣는 출력 차원 수) 만 바꾼 arm 이 B7 의 IntPhys 2 짝에서 정확 VJS 와 같은 짝 판정을 내리면서 peak VRAM·시간이
크게 주는가. 확률적 trace 추정 (SLQ·Hutchinson) 과 rSVD (B6·B10 에서 접음) 는 쓰지 않는다.

  python -m utils_local.physical_aware.b26_lowvram measure --data_root <IntPhys2/Main> --list <B7>/B6_list_Main.csv --model_key <vjepa2-vitl-fpc64-256> \
      --record_dir <B26>/record --arms lv_bf16_r512_c8,lv_bf16_r256_c8 --T 8 --fps 4 [--batch_size 1] [--yield_gpu 1]
  python -m utils_local.physical_aware.b26_lowvram report --list <B7>/B6_list_Main.csv --exact <B7>/exact/<TAG>/scores.jsonl \
      --exact_cond <B7>/exact/<TAG>/condition.json --exact_timing <B7>/exact/<TAG>/timing.csv --record_dir <B26>/record --arms … --eval_dir <B26>/eval

arm 이름 = lv_<fp32|bf16>_r<해상도>_c<jac chunk>. r = 정확과 같은 전처리 (processor, 256×256) 뒤 frame 을 r×r 로 bilinear (antialias) 줄인 것
  (r = 256 이면 그대로). RoPE 위치는 vjepa2_torch.set_grid(model, r, r) 로 r/16 × r/16 격자에 맞춤 (Codex r1). J 는 줄인 입력에 대한 것
  (열 수 3·T·r²). 나머지 (T·fps·window·eps 1e-6·svd auto: J > 4 GiB 면 J 를 CPU 에 두고 gram) 는 정확과 같음.
기록 (<record_dir>/<arm>/): condition.json (batch·device·GPU 포함, 다르면 멈춤, exit 2), scores.jsonl (id, score), timing.csv (id, batch_size, total_s
  (decode·전처리·resize 포함), compute_s, jacobian_s, svd_s, peak_vram_mib = torch.cuda.max_memory_allocated, peak_vram_reserved_mib, device, gpu, finished_utc).
  같은 명령 → 유한 score 와 유효한 timing 줄이 둘 다 있는 id 만 끝난 것으로 건너뜀 (timing 을 먼저, score 를 나중에 씀; 같은 id 는 마지막 줄). 끊긴 마지막 줄은 b7_report.repair_tail 로 떼어 냄. kill·Ctrl-C = 중단 (progress.json stopped).
판정 (report, 미리 정함; arm 마다): 예 = 목록 전체 (40 video·20 짝) 가 있고, 짝 방향 (Possible − Impossible 부호) 의 정확과 일치율 ≥ 0.8 (b10_report.evaluate 의 (b)),
  peak VRAM ≤ 0.5 × 정확, 시간 ≤ 0.5 × 정확 (같은 batch·같은 GPU 로 잰 공통 video 평균). 목록이 빠지면 판단 불가. verdict = 어떤 arm 이 예면 예.
  시간·VRAM 이 유효하지 않으면 (NaN·0) 판단 불가. 정확 VJS 조건 (model·T·fps·stride·window·transform none·eps·preprocess) 이 지금과 다르거나 arm 의
  condition.json 이 없으면 비교하지 않음 (exit 3). report --check_only 1 = GPU 측정 전에 정확 timing 에 같은 batch 의 줄이 있는지까지 확인.
  함께 적음: (a) 타당 안 Spearman, (c) 경향 결론, κ, 짝 diff Spearman.
exit: 0 끝, 1 비유한 score·오류, 2 조건 다름, 3 (report) 정확 조건이 다름, 75 다른 GPU 작업에 양보.
"""
import argparse
import csv
import json
import math
import os
import re
import signal
import sys
import time

PAUSED = 75
ROOT_DIR = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
ARM_RE = re.compile(r"^lv_(fp32|bf16)_r(\d+)_c(\d+)$")
TIMING_COLS = ["id", "arm", "batch_size", "total_s", "compute_s", "jacobian_s", "svd_s", "svd", "jac_chunk", "res", "dtype",
               "peak_vram_mib", "peak_vram_reserved_mib", "T", "device", "gpu", "finished_utc"]
EPS = 1e-6           # 정확 VJS (measure.py 기본, B7 condition.json) 와 같음
MAX_VRAM_RATIO = 0.5
MAX_TIME_RATIO = 0.5


def parse_arm(name):
    m = ARM_RE.match(name.strip())
    if not m:
        raise ValueError(f"arm 이름은 lv_<fp32|bf16>_r<해상도>_c<jac chunk>: {name}")
    r, c = int(m.group(2)), int(m.group(3))
    if r < 16 or r % 16 or c < 1:
        raise ValueError(f"해상도는 16 의 배수 (patch 16), chunk ≥ 1: {name}")
    return {"dtype": m.group(1), "res": r, "chunk": c}


def parse_arms(s):
    names = [x.strip() for x in str(s).split(",") if x.strip()]
    if not names or len(set(names)) != len(names):
        raise ValueError(f"--arms: 비었거나 겹침: {s}")
    for n in names:
        parse_arm(n)
    return names


def resize(x, res):
    """x [B, T, 3, H, W] (정규화된 입력) → [B, T, 3, res, res] (bilinear, antialias). 같은 크기면 그대로."""
    import torch.nn.functional as F
    B, T, C, H, W = x.shape
    if H == res and W == res:
        return x
    y = F.interpolate(x.reshape(B * T, C, H, W).float(), size=(res, res), mode="bilinear", align_corners=False, antialias=True)
    return y.reshape(B, T, C, res, res).to(x.dtype)


def condition(a, arm, names, hw):
    from utils_local.physical_aware.b10_approx import list_sha, rel
    from utils_local.jepa_score.measure import model_fingerprint      # 가중치 파일 전체 sha256 (Codex r2)
    from utils_local.jepa_score import videos
    from utils_local.jepa_score import vjepa2_score as V
    return {"model": os.path.basename(os.path.normpath(a.model_key)), "model_key": rel(a.model_key),
            "model_fingerprint": model_fingerprint(a.model_key), "data_root": rel(a.data_root), "list_sha": list_sha(names),
            "n_list": len(names), "T": a.T, "fps": a.fps, "stride": a.stride, "window": a.window, "eps": EPS, "arm": arm, **parse_arm(arm),
            "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}", "transform": "none",
            "method": "vjepa2_score.jepa_score on resized input (svd auto, set_grid)", "batch_size": a.batch_size, "hw": hw}


def cmd_measure(a):
    import torch
    from utils_local.check import gpu_guard
    from utils_local.jepa_score import vjepa2_score as V
    from utils_local.jepa_score.measure import read_list, utc, write_json
    from utils_local.physical_aware.b10_approx import read_clip, read_done_scores
    from utils_local.physical_aware.b7_report import repair_tail
    arms = parse_arms(a.arms)
    names = read_list(a.list)
    full = list(names)
    if a.limit:
        names = names[:a.limit]
    dirs = {arm: os.path.join(a.record_dir, arm) for arm in arms}
    hw = f"{a.device}|{torch.cuda.get_device_name(torch.device(a.device)) if a.device.startswith('cuda') and torch.cuda.is_available() else 'cpu'}"
    for arm, d in dirs.items():
        os.makedirs(d, exist_ok=True)
        cond = condition(a, arm, full, hw); p = os.path.join(d, "condition.json")
        if os.path.exists(p):
            old = json.load(open(p))
            if old != cond:
                print(f"Error: {d} 는 다른 조건의 결과: { {k: (old.get(k), v) for k, v in cond.items() if old.get(k) != v} } → 섞지 않음", flush=True)
                return 2
        else:
            if os.path.exists(os.path.join(d, "scores.jsonl")) or os.path.exists(os.path.join(d, "timing.csv")):
                print(f"Error: {d} 에 점수·시간이 있는데 condition.json 이 없음 → 조건을 모르는 결과와 섞지 않음 (옮긴 뒤 다시)", flush=True)
                return 2
            write_json(p, cond)
    sp = {arm: os.path.join(d, "scores.jsonl") for arm, d in dirs.items()}
    for arm, d in dirs.items():                   # 끊긴 마지막 줄을 먼저 떼어 낸 뒤 완료 목록을 셈 (Codex r3)
        repair_tail(sp[arm]); repair_tail(os.path.join(d, "timing.csv"))
    todo = {arm: [n for n in names if n not in (read_done_scores(sp[arm]) & timing_done(os.path.join(d, "timing.csv")))] for arm, d in dirs.items()}
    prog = os.path.join(a.record_dir, "progress.json")
    state = {"status": "running", "pid": os.getpid(), "total": len(names), "arms": {arm: {"done": len(names) - len(todo[arm])} for arm in arms}}

    def progress(**kw):
        state.update(kw, updated_utc=utc()); write_json(prog, state)
    for arm in arms:
        print(f"[b26] {arm}: {len(names) - len(todo[arm])} 끝남, {len(todo[arm])} 남음", flush=True)
    if not any(todo.values()):
        progress(status="completed"); return 0
    device = torch.device(a.device); cuda = device.type == "cuda"
    if cuda and a.yield_gpu and gpu_guard.other_compute_pids():
        progress(status="paused", message="다른 compute process"); return PAUSED
    progress()

    def on_term(signum, frame):
        raise SystemExit(128 + signum)
    old = signal.signal(signal.SIGTERM, on_term)
    n_bad = 0
    try:
        proc = V.load_processor(a.model_key)
        gpu = torch.cuda.get_device_name(device) if cuda else "cpu"
        first = True
        for arm in arms:              # arm 우선 (앞 arm 이 끝나야 다음); arm 마다 model 을 그 정밀도로 다시 적재
            if not todo[arm]:
                continue
            cfg = parse_arm(arm)
            model = V.load_vjepa2(a.model_key, device, dtype=torch.bfloat16 if cfg["dtype"] == "bf16" else torch.float32)
            V.vjepa2_torch.set_grid(model, cfg["res"], cfg["res"])     # RoPE 격자 = 입력 해상도 (Codex r1)
            tp = os.path.join(dirs[arm], "timing.csv")
            repair_tail(sp[arm]); repair_tail(tp)
            new = not os.path.exists(tp) or os.path.getsize(tp) == 0
            with open(sp[arm], "a") as fs, open(tp, "a", newline="") as ft:
                tw = csv.DictWriter(ft, fieldnames=TIMING_COLS)
                if new:
                    tw.writeheader(); ft.flush()
                L = todo[arm]
                for s in range(0, len(L), a.batch_size):
                    if cuda and a.yield_gpu and not first and gpu_guard.other_compute_pids():
                        progress(status="paused", message="다른 compute process"); return PAUSED
                    first = False
                    ids, xs, dec = L[s:s + a.batch_size], [], 0.0
                    for n in ids:
                        t0 = time.perf_counter()
                        frames, _ = read_clip(a.data_root, n, a.T, a.fps, a.stride, a.window)
                        xs.append(V.preprocess(proc, frames)); dec += time.perf_counter() - t0
                    t0 = time.perf_counter()
                    x = resize(torch.stack(xs), cfg["res"]).to(device); del xs
                    dec += time.perf_counter() - t0                       # resize 도 전처리 시간에 (Codex r1)
                    if cuda:
                        torch.cuda.synchronize(); torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(device)
                    t0 = time.perf_counter(); info = {}
                    score, _ = V.jepa_score(model, x, chunk=cfg["chunk"], eps=EPS, svd="auto", info=info)
                    if cuda:
                        torch.cuda.synchronize()
                    comp = time.perf_counter() - t0
                    peak = torch.cuda.max_memory_allocated(device) / (1 << 20) if cuda else 0.0
                    peak_r = torch.cuda.max_memory_reserved(device) / (1 << 20) if cuda else 0.0
                    now = utc(); B = len(ids)
                    for j, n in enumerate(ids):
                        v = float(score[j])
                        if not math.isfinite(v):
                            n_bad += 1; print(f"[b26] {arm} {n}: 비유한 score → 기록 안 함", flush=True); continue
                        tw.writerow({"id": n, "arm": arm, "batch_size": B, "total_s": f"{(comp + dec) / B:.3f}", "compute_s": f"{comp / B:.3f}",
                                     "jacobian_s": f"{info.get('jacobian_s', float('nan')) / B:.3f}", "svd_s": f"{info.get('svd_s', float('nan')) / B:.3f}",
                                     "svd": info.get("svd"), "jac_chunk": cfg["chunk"], "res": cfg["res"], "dtype": cfg["dtype"],
                                     "peak_vram_mib": f"{peak:.0f}", "peak_vram_reserved_mib": f"{peak_r:.0f}", "T": a.T,
                                     "device": str(device), "gpu": gpu, "finished_utc": now}); ft.flush()
                        fs.write(json.dumps({"id": n, "arm": arm, "score": v}) + "\n"); fs.flush(); os.fsync(fs.fileno())
                        print(f"[b26] {arm} {n} S {v:.3f} {(comp + dec) / B:.2f} s peak {peak:.0f} MiB", flush=True)
                    del x
                    state["arms"][arm]["done"] += B; progress(last_id=ids[-1], arm=arm)
            del model
            if cuda:
                torch.cuda.empty_cache()
        if n_bad:
            progress(status="failed", message=f"비유한 score {n_bad} 개"); return 1
        progress(status="completed"); print(f"[Done] b26 measure -> {a.record_dir}", flush=True); return 0
    except (KeyboardInterrupt, SystemExit) as e:
        progress(status="stopped", message=f"중단: {type(e).__name__} {e}".strip()); raise
    except BaseException as e:
        progress(status="failed", message=f"{type(e).__name__}: {e}"[:300]); raise
    finally:
        signal.signal(signal.SIGTERM, old)


def _pos(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return False
    return math.isfinite(x) and x > 0


def timing_rows(path):
    """timing.csv → {id: 마지막 줄} (같은 id 는 마지막 줄이 이김)."""
    out = {}
    if os.path.exists(path):
        for r in csv.DictReader(open(path, newline="")):
            if r.get("id"):
                out[r["id"]] = r
    return out


def timing_done(path):
    """id 별 마지막 줄의 total_s·compute_s·peak_vram_mib·batch_size 가 모두 유한한 양수인 id (Codex r2)."""
    need = ("total_s", "compute_s", "peak_vram_mib", "batch_size")
    return {i for i, r in timing_rows(path).items()
            if all(r.get(c) not in (None, "") for c in TIMING_COLS) and all(_pos(r.get(k)) for k in need)}


# ---------------------------------------------------------------- report (CPU)
def arm_verdict(ev, tm):
    """ev = b10_report.evaluate 결과, tm = 시간·VRAM 비 → (판정, 이유)."""
    if not ev["complete"] or not tm["n_timed"]:
        return "판단 불가", "목록의 video·짝 또는 공통 시간 기록이 빠짐"
    good = lambda x: isinstance(x, (int, float)) and math.isfinite(x) and x > 0
    if not (good(tm.get("vram_ratio")) and good(tm.get("time_ratio"))):
        return "판단 불가", f"시간·VRAM 비가 유효하지 않음 (VRAM 비 {tm.get('vram_ratio')}, 시간 비 {tm.get('time_ratio')})"
    ok = (ev["b_pass"] and tm["vram_ratio"] <= MAX_VRAM_RATIO and tm["time_ratio"] <= MAX_TIME_RATIO)
    return ("예" if ok else "아니오"), (f"짝 일치 {ev['pair_direction_agreement']:.3f} (≥ 0.8), VRAM 비 {tm['vram_ratio']:.3f}, "
                                      f"시간 비 {tm['time_ratio']:.3f} (≤ {MAX_VRAM_RATIO}·{MAX_TIME_RATIO})")


def cmd_report(a):
    import statistics
    from utils_local.physical_aware.b10_report import evaluate
    from utils_local.physical_aware.b11_pairs import _atomic_csv, _atomic_json
    from utils_local.physical_aware.b6_report import read_jsonl, timing_at
    from utils_local.physical_aware.b7_report import common_timing_hw, fin, read_timing_hw
    from utils_local.jepa_score.measure import read_list
    from utils_local.jepa_score import videos
    from utils_local.jepa_score import vjepa2_score as V
    if not (a.model_key and a.data_root):
        print("[b26 report] --model_key·--data_root 가 있어야 B7 정확·arm 의 출처를 확인함 → 비교 안 함", flush=True); return 3
    ec = json.load(open(a.exact_cond))
    want = {"T": a.T, "fps": a.fps, "window": a.window, "eps": EPS, "stride": a.stride, "transform": "none",
            "model": os.path.basename(os.path.normpath(a.model_key)), "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"}
    bad = {k: (ec.get(k), v) for k, v in want.items() if ec.get(k) != v}
    if ec.get("train_T", 0) not in (0, None):                 # 학습 frame 을 따로 쓴 측정은 비교하지 않음 (Codex r3)
        bad["train_T"] = (ec.get("train_T"), 0)
    extra = set(ec) - set(want) - {"train_T", "transform_seed"}
    if extra:
        bad["unknown_keys"] = (sorted(extra), None)
    if bad:
        print(f"[b26 report] 정확 VJS 의 조건이 다름 (그곳, 여기): {bad} → 비교 안 함", flush=True); return 3
    # B7 정확의 입력·checkpoint 출처: source.json (지문) 또는 args.json (경로) 이 지금과 같아야 함 (Codex r2)
    from utils_local.jepa_score.measure import model_fingerprint
    ed = os.path.dirname(os.path.abspath(a.exact))
    same = lambda x, y: bool(x) and bool(y) and os.path.realpath(x) == os.path.realpath(y)
    src_p, args_p = os.path.join(ed, "source.json"), os.path.join(ed, "args.json")
    absr = lambda x: x if (not x or os.path.isabs(x)) else os.path.join(ROOT_DIR, x)
    cur_fp = model_fingerprint(a.model_key)
    if os.path.exists(src_p):
        src = json.load(open(src_p))
        if src.get("model_fingerprint") != cur_fp or not same(absr(src.get("data_root")), a.data_root):
            print(f"[b26 report] B7 정확의 source.json (checkpoint 지문·data_root) 이 지금과 다름 → 비교 안 함", flush=True); return 3
    if os.path.exists(args_p):
        ar = json.load(open(args_p))
        if not (same(absr(ar.get("data_root")), a.data_root) and same(absr(ar.get("model_key")), a.model_key)):
            print(f"[b26 report] B7 정확의 data_root·model_key ({ar.get('data_root')}, {ar.get('model_key')}) 가 지금과 다름 → 비교 안 함", flush=True); return 3
    elif not os.path.exists(src_p):
        print(f"[b26 report] B7 정확의 출처 (source.json·args.json) 가 없음 → 비교 안 함", flush=True); return 3
    ex_rows = read_timing_hw([a.exact_timing])
    if not any(x[0] == a.timing_batch for x in ex_rows.values()):
        print(f"[b26 report] 정확 VJS timing 에 batch {a.timing_batch} 줄이 없음 (있는 batch {sorted({x[0] for x in ex_rows.values()})}) "
              f"→ B26_BATCH 를 정확과 같게", flush=True); return 3
    if a.check_only:
        print("[b26 report] 정확 조건·batch 확인 통과", flush=True); return 0
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    names = read_list(a.list)
    ex = {i: r["score"] for i, r in read_jsonl(a.exact).items() if i in meta and fin(r.get("score"))}
    ex_tm = ex_rows
    rows, out = [], {"arms": {}, "criterion": {"min_pair_agree": 0.8, "max_vram_ratio": MAX_VRAM_RATIO, "max_time_ratio": MAX_TIME_RATIO}}
    for arm in parse_arms(a.arms):
        d = os.path.join(a.record_dir, arm)
        cp = os.path.join(d, "condition.json")
        if not os.path.exists(cp):
            print(f"[b26 report] {arm}: condition.json 없음 → 비교 안 함 (measure 먼저)", flush=True); return 3
        c = json.load(open(cp))
        from utils_local.physical_aware.b10_approx import list_sha
        bad = {k: (c.get(k), v) for k, v in {"T": a.T, "fps": a.fps, "window": a.window, "stride": a.stride, "eps": EPS, "transform": "none",
                                               "list_sha": list_sha(names), "arm": arm, "batch_size": a.timing_batch,
                                               "model": ec.get("model"), "preprocess": ec.get("preprocess")}.items() if c.get(k) != v}
        if c.get("model_fingerprint") != cur_fp:
            bad["model_fingerprint"] = ("arm", "지금")
        if a.data_root and not same(os.path.join(ROOT_DIR, c.get("data_root", "")) if not os.path.isabs(c.get("data_root", "")) else c.get("data_root"), a.data_root):
            bad["data_root"] = (c.get("data_root"), a.data_root)
        if bad:
            print(f"[b26 report] {arm}: 조건이 정확·지금과 다름 (그곳, 여기) {bad} → 비교 안 함", flush=True); return 3
        sp = os.path.join(d, "scores.jsonl")
        sc = {i: r["score"] for i, r in read_jsonl(sp).items() if i in meta and fin(r.get("score"))} if os.path.exists(sp) else {}
        ev = evaluate(meta, ex, sc)
        atm = read_timing_hw([os.path.join(d, "timing.csv")])
        (sa, se), n, hw = common_timing_hw([atm, ex_tm], list(meta), a.timing_batch)
        bad_rows = [x for x in sa + se if not (_pos(x[1]) and _pos(x[2]))]
        mean = lambda xs: statistics.fmean(xs) if xs else float("nan")
        t, v = mean([x[1] for x in sa]), mean([x[2] for x in sa])            # 공통 video 의 평균 (시간·peak VRAM 둘 다; Codex r2)
        et, evr = mean([x[1] for x in se]), mean([x[2] for x in se])
        ok = n and not bad_rows
        tm = {"n_timed": n, "timing_hw": hw, "n_bad_rows": len(bad_rows), "time_s": t, "peak_vram_mib": v, "exact_time_s": et, "exact_peak_vram_mib": evr,
              "time_ratio": t / et if ok and et else float("nan"), "vram_ratio": v / evr if ok and evr else float("nan"),
              "peak_vram_mib_max": max((x[2] for x in sa), default=float("nan"))}
        verdict, why = arm_verdict(ev, tm)
        keep = {k: ev[k] for k in ("pair_direction_agreement", "pair_direction_kappa", "pair_diff_spearman", "spearman_possible",
                                   "spearman_all", "a_pass", "b_pass", "c_pass", "complete", "n_videos")}
        out["arms"][arm] = {**parse_arm(arm), **keep, **tm, "verdict": verdict, "reason": why}
        rows.append([arm, verdict, keep["pair_direction_agreement"], keep["spearman_possible"], keep["c_pass"], tm["time_s"], tm["exact_time_s"],
                     tm["time_ratio"], tm["peak_vram_mib"], tm["exact_peak_vram_mib"], tm["vram_ratio"], tm["n_timed"]])
    vs = [x["verdict"] for x in out["arms"].values()]
    out["verdict"] = "예" if "예" in vs else ("판단 불가" if "판단 불가" in vs else "아니오")
    os.makedirs(a.eval_dir, exist_ok=True)
    _atomic_json(os.path.join(a.eval_dir, f"{a.name}_table.json"), json.loads(json.dumps(out, default=str).replace("NaN", "null")))
    _atomic_csv(os.path.join(a.eval_dir, f"{a.name}_table.csv"),
                ["arm", "verdict", "pair_agree", "spearman_possible", "trend_same", "time_s", "exact_time_s", "time_ratio",
                 "peak_vram_mib", "exact_peak_vram_mib", "vram_ratio", "n_timed"], rows)
    print(f"[b26 report] verdict {out['verdict']}: " + " | ".join(f"{k}: {x['verdict']} ({x['reason']})" for k, x in out["arms"].items()), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("measure")
    s.add_argument("--data_root", required=True); s.add_argument("--list", required=True); s.add_argument("--model_key", required=True)
    s.add_argument("--record_dir", required=True); s.add_argument("--arms", required=True)
    s.add_argument("--T", type=int, default=8); s.add_argument("--fps", type=float, default=4.0); s.add_argument("--stride", type=int, default=0)
    s.add_argument("--window", default="center", choices=["center", "start"]); s.add_argument("--batch_size", type=int, default=1)
    s.add_argument("--limit", type=int, default=0); s.add_argument("--device", default="cuda"); s.add_argument("--yield_gpu", type=int, default=0)
    s = sub.add_parser("report")
    s.add_argument("--list", required=True); s.add_argument("--exact", required=True); s.add_argument("--exact_cond", required=True)
    s.add_argument("--exact_timing", required=True); s.add_argument("--record_dir", required=True); s.add_argument("--arms", required=True)
    s.add_argument("--eval_dir", required=True); s.add_argument("--name", default="B26"); s.add_argument("--timing_batch", type=int, default=1)
    s.add_argument("--T", type=int, default=8); s.add_argument("--fps", type=float, default=4.0); s.add_argument("--window", default="center")
    s.add_argument("--stride", type=int, default=0); s.add_argument("--model_key", default="", help="지금 V-JEPA 2 폴더 (정확의 model 이름과 맞댐)")
    s.add_argument("--check_only", type=int, default=0, choices=[0, 1])
    s.add_argument("--data_root", default="", help="지금 IntPhys 2 폴더 (B7·arm 의 data_root 와 맞댐)")
    a = ap.parse_args(argv)
    try:
        parse_arms(a.arms)
    except ValueError as e:
        ap.error(str(e))
    if a.cmd == "measure" and a.batch_size < 1:
        ap.error("--batch_size ≥ 1")
    if a.cmd == "measure" and not a.device.startswith("cuda"):
        ap.error("--device 는 cuda 만 (peak VRAM 을 재는 실험; Codex r4)")
    return cmd_measure(a) if a.cmd == "measure" else cmd_report(a)


if __name__ == "__main__":
    sys.exit(main())
