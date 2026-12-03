"""B5 여러 LoRA arm 비교 (CPU): base 와 arm 마다 같은 prompt·seed 짝 차이 (arm − base) + 움직임 보정 줄.

  python -m utils_local.physical_aware.b5_arms --base <eval/base> --arm vjs_rw=<eval/vjs_lora> --arm vjs_draft=<eval/vjs_draft> \
      --jepa_sub jepa_T=8_stride=2 --metrics_sub pgml_metrics/metrics.jsonl --out_dir <B5> [--jepa_sign 1] [--min_valid 0.05]
입력은 b5_compare 와 같음 (gen list.csv, <jepa_sub>/scores.jsonl, <metrics_sub>). b5_compare (arm 하나, 기본 B5) 는 그대로 두고 이것은 B5_DRAFT=1 일 때만.
출력 (--out_dir, 이름 앞 --prefix 기본 b5_arms):
  <prefix>_table.csv   (arm, 지표) 한 줄: b5_compare 와 같은 열 + 움직임 보정 adj_method, adj_n, adj_effect, adj_slope, adj_p
  <prefix>_pairs.csv   (arm, prompt, seed) 한 줄: 지표마다 base·arm·diff, d_u_mag, pix_l1
  <prefix>_table.json  같은 표 + arm 별 pix_l1
  <prefix>_table.png   지표마다 arm 별 짝 차이 막대
움직임 보정 (u_mag 이 LoRA 로 크게 바뀌어서; LPMC·PGML·CLIP Temporal 은 움직임이 적으면 '좋아짐'):
  regression (짝 ≥ --min_reg_n, 기본 6): Δmetric_i = a + b·Δu_mag_i 최소제곱 → a = Δu_mag=0 에서의 효과, t 검정 (df = n−2) 양쪽 p.
  subset (짝이 적거나 Δu_mag 분산 0): |Δu_mag| < 중앙값 인 짝만의 평균 차이와 부호 검정 p.
  u_mag 자체는 보정 없음. LPMC 계열 gate (valid_frac) 는 b5_compare 와 같음.
  (2026-11-17 Codex r1) main 은 u_gate=True (CLIP·JEPA 보정에서도 Δu_mag 를 쓰는 짝은 양쪽 valid_frac ≥ min_valid) ·
  strict=True (보정이 식별 안 되면 — 모든 |Δu_mag| 같음, 회귀 분산 0 — effect·p = None) 로 부름. 짝 prompt·측정 condition 확인은 b5_compare 와 같음."""
import argparse
import csv
import json
import math
import os
import statistics

from utils_local.jepa_reward.reward import read_scores
from utils_local.physical_aware.b2_compare import clean, sign_p
from utils_local.physical_aware.b5_compare import METRICS, check_conditions, fin, pair_rows, pix_l1, summarize_metric
from utils_local.physical_aware.b5_metrics import read_done


def t_two_sided(t, df):
    """양쪽 t 검정 p (scipy.stats.t). scipy 가 없으면 NaN (= 계산 불가; 정규 근사는 작은 df 에서 p 를 줄여 쓰지 않음)."""
    try:
        from scipy.stats import t as T
    except ImportError:
        return float("nan")
    return float(2 * T.sf(abs(t), df))


def reg_intercept(dm, du):
    """dm = a + b·du 최소제곱 → (a, b, p_a, n). 짝 < 3 이거나 du 분산 0 이면 None."""
    n = len(dm)
    if n < 3:
        return None
    mu, mm = statistics.fmean(du), statistics.fmean(dm)
    sxx = sum((x - mu) ** 2 for x in du)
    if sxx <= 0:
        return None
    b = sum((x - mu) * (y - mm) for x, y in zip(du, dm)) / sxx
    a = mm - b * mu
    rss = sum((y - a - b * x) ** 2 for x, y in zip(du, dm))
    s2 = rss / (n - 2) if n > 2 else float("nan")
    se = math.sqrt(s2 * (1 / n + mu ** 2 / sxx)) if s2 == s2 else float("nan")
    if not se or not math.isfinite(se):
        p = 0.0 if a != 0 and se == 0 else float("nan")
    else:
        p = t_two_sided(a / se, n - 2)
    return a, b, p, n


def valid_ok(side, min_valid):
    """valid_frac 이 유한하고 ≥ min_valid 일 때만 유효 (NaN·None·누락 = 무효)."""
    v = side.get("valid_frac")
    return fin(v) and v >= min_valid


def motion_adjust(pairs, key, gate=False, min_valid=0.05, min_reg_n=6, u_gate=None, strict=False):
    """→ dict(method, n, effect, slope, p). key == u_mag 이면 method none.
    u_gate: u_mag 자체의 유효성 (양쪽 valid_frac ≥ min_valid) 을 대상 지표의 gate 와 따로 검사 (None = gate 와 같게; B5 기존 동작).
    gate 를 쓰는 짝은 양쪽 valid_frac 이 유한하고 ≥ min_valid 여야 함 (NaN·누락 = 무효).
    strict: 보정이 식별 안 되면 effect None (B9 판정용). 짝 ≥ min_reg_n 인데 Δu_mag 분산 0 이면 회귀 불가 → None,
      subset 에서 |Δu_mag| < 중앙값 인 짝이 없으면 (모든 |Δu_mag| 같음) → None. strict=False (B5 기본) 는 예전처럼 subset (≤ 중앙값) 로 내려감."""
    if key == "u_mag":
        return {"method": "none", "n": 0, "effect": None, "slope": None, "p": None}
    dm, du = [], []
    use_gate = gate or (gate if u_gate is None else u_gate)
    for p in pairs:
        xb, xl, ub, ul = p["base"].get(key), p["lora"].get(key), p["base"].get("u_mag"), p["lora"].get("u_mag")
        if not all(fin(v) for v in (xb, xl, ub, ul)):
            continue
        if use_gate and not (valid_ok(p["base"], min_valid) and valid_ok(p["lora"], min_valid)):
            continue
        dm.append(xl - xb); du.append(ul - ub)
    r = reg_intercept(dm, du) if len(dm) >= min_reg_n else None
    if r is not None:
        a, b, pa, n = r
        return {"method": "regression", "n": n, "effect": a, "slope": b, "p": pa}
    if strict and len(dm) >= min_reg_n:
        return {"method": "regression_unidentifiable", "n": len(dm), "effect": None, "slope": None, "p": None}
    if not dm:
        return {"method": "subset", "n": 0, "effect": None, "slope": None, "p": None}
    med = statistics.median(abs(x) for x in du)
    sub = [m for m, u in zip(dm, du) if abs(u) < med]
    if not sub:
        if strict:
            return {"method": "subset_unidentifiable", "n": 0, "effect": None, "slope": None, "p": None}
        sub = [m for m, u in zip(dm, du) if abs(u) <= med]
    up, down = sum(x > 0 for x in sub), sum(x < 0 for x in sub)
    return {"method": "subset", "n": len(sub), "effect": statistics.fmean(sub), "slope": None, "p": sign_p(up, up + down)}


def load_side(d, jepa_sub, metrics_sub):
    m = {k: dict(v) for k, v in read_done(os.path.join(d, metrics_sub)).items()}
    for k, s in read_scores(os.path.join(d, jepa_sub, "scores.jsonl")).items():
        m.setdefault(k, {})["jepa_score"] = s
    return m, list(csv.DictReader(open(os.path.join(d, "list.csv"))))


def plot(res, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    arms = list(res); keys = [k for k, *_ in METRICS]
    cols = ["#2850c8", "#e08a1e", "#3a9a5a", "#8a3ab9"]
    fig, axs = plt.subplots(2, 4, figsize=(14, 6.6), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, k in zip(axs.flat, keys):
        ax.axis("on"); w = 0.8 / len(arms)
        for i, arm in enumerate(arms):
            s = res[arm]["metrics"][k]
            ax.bar([j + (i - (len(arms) - 1) / 2) * w for j in range(len(s["diffs"]))], s["diffs"], width=w, color=cols[i % 4],
                   label=f"{arm}: {s['mean_diff']:+.3g}, p={s['sign_p']:.2g}" if s["n"] else arm)
        ax.axhline(0, color="k", lw=0.8); ax.set_title(res[arms[0]]["metrics"][k]["name"] + " (arm − base)", fontsize=8)
        ax.legend(fontsize=6); ax.tick_params(labelsize=6)
    fig.suptitle("B5 arms: per-pair differences vs base (sign p in legend)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--arm", action="append", required=True, help="이름=폴더 (여러 번)")
    ap.add_argument("--jepa_sub", required=True); ap.add_argument("--metrics_sub", default="pgml_metrics/metrics.jsonl")
    ap.add_argument("--out_dir", required=True); ap.add_argument("--prefix", default="b5_arms")
    ap.add_argument("--jepa_sign", type=float, default=1.0); ap.add_argument("--min_valid", type=float, default=0.05)
    ap.add_argument("--min_reg_n", type=int, default=6); ap.add_argument("--max_frames", type=int, default=0)
    a = ap.parse_args(argv)
    from utils_local.jepa_reward.gen import check_ids
    check_ids([a.prefix], "--prefix")
    check_conditions([a.base] + [x.split("=", 1)[1] for x in a.arm], [a.jepa_sub, os.path.dirname(a.metrics_sub)])
    bv, bl = load_side(a.base, a.jepa_sub, a.metrics_sub)
    res, prow = {}, []
    for spec in a.arm:
        name, d = spec.split("=", 1)
        av, al = load_side(d, a.jepa_sub, a.metrics_sub)
        pairs = pair_rows(bl, al, bv, av)
        for p in pairs:
            try:
                p["pix_l1"] = pix_l1(os.path.join(a.base, p["video_base"]), os.path.join(d, p["video_lora"]), a.max_frames)
            except Exception:
                p["pix_l1"] = float("nan")
        mt = {}
        for key, mname, direction, gate in METRICS:
            dr = (1 if a.jepa_sign >= 0 else -1) if direction is None else direction
            s = summarize_metric(pairs, key, dr, gate, a.min_valid); s["name"] = mname
            s["adj"] = motion_adjust(pairs, key, gate, a.min_valid, a.min_reg_n, u_gate=True, strict=True)
            mt[key] = s
        px = [p["pix_l1"] for p in pairs if fin(p["pix_l1"])]
        res[name] = {"dir": os.path.abspath(d), "n_pairs": len(pairs), "metrics": mt,
                     "pix_l1": {"n": len(px), "mean": statistics.fmean(px) if px else None}}
        for p in pairs:
            row = {"arm": name, "prompt_id": p["prompt_id"], "seed": p["seed"]}
            for k, *_ in METRICS:
                xb, xl = p["base"].get(k), p["lora"].get(k)
                row.update({f"{k}_base": xb, f"{k}_arm": xl, f"{k}_diff": (xl - xb) if fin(xb) and fin(xl) else None})
            row["pix_l1"] = p["pix_l1"]; prow.append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, a.prefix)
    tc = ["arm", "metric", "key", "direction", "n", "n_dropped_invalid", "mean_base", "mean_arm", "mean_diff", "median_diff", "sd_diff",
          "n_up", "n_down", "n_better", "sign_p", "wilcoxon_p", "adj_method", "adj_n", "adj_effect", "adj_slope", "adj_p"]
    f6 = lambda x: "" if x is None else (f"{x:.6g}" if isinstance(x, float) else x)
    with open(base + "_table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(tc)
        for arm, r in res.items():
            for k, s in r["metrics"].items():
                ad = s["adj"]
                w.writerow([arm, s["name"], k] + [f6(s[c]) for c in ("direction", "n", "n_dropped_invalid", "mean_base", "mean_lora", "mean_diff",
                           "median_diff", "sd_diff", "n_up", "n_down", "n_better", "sign_p", "wilcoxon_p")]
                           + [ad["method"], ad["n"], f6(ad["effect"]), f6(ad["slope"]), f6(ad["p"])])
            w.writerow([arm, "Pixel L1 vs base", "pix_l1", "", r["pix_l1"]["n"], "", "", "", f6(r["pix_l1"]["mean"])] + [""] * 12)
    with open(base + "_pairs.csv", "w", newline="") as f:
        cols = list(prow[0]) if prow else ["arm"]
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in prow:
            w.writerow({k: f6(v) for k, v in r.items()})
    out = {arm: {"n_pairs": r["n_pairs"], "pix_l1": r["pix_l1"], "dir": r["dir"],
                 "metrics": {k: {c: v for c, v in s.items() if c != "diffs"} for k, s in r["metrics"].items()},
                 "sign_p_lt_0.05": [s["name"] for s in r["metrics"].values() if fin(s["sign_p"]) and s["sign_p"] < 0.05],
                 "adj_p_lt_0.05": [s["name"] for s in r["metrics"].values() if fin(s["adj"]["p"]) and s["adj"]["p"] < 0.05]}
           for arm, r in res.items()}
    json.dump(clean({"arms": out, "jepa_sign": a.jepa_sign, "min_valid": a.min_valid, "min_reg_n": a.min_reg_n,
                     "note": "arm − base, 같은 prompt·seed 짝. 부호·Wilcoxon 양쪽, 보정 없음. adj = Δmetric ~ Δu_mag 회귀 절편 (또는 subset)."}),
              open(base + "_table.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(res, base + "_table.png")
    for arm, r in res.items():
        for k, s in r["metrics"].items():
            ad = s["adj"]
            print(f"[b5_arms] {arm:<10} {s['name']:<18} n={s['n']:>2} diff {s['mean_diff']:+.4g} up {s['n_up']} down {s['n_down']} "
                  f"sign p {s['sign_p']:.3g} wil p {s['wilcoxon_p']:.3g} | adj[{ad['method']}] "
                  + ("-" if ad["effect"] is None else f"{ad['effect']:+.4g} p {ad['p']:.3g}"))
        print(f"[b5_arms] {arm:<10} pix_l1 mean {r['pix_l1']['mean']}")
    print(f"[b5_arms] -> {base}_{{table.csv,table.json,table.png,pairs.csv}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
