"""B5 짝 비교 (CPU): 같은 prompt·seed 의 base (LoRA 없음) 와 VJS-LoRA video 를 짝지어 지표마다 차이 VJS-LoRA − base.

  python -m utils_local.physical_aware.b5_compare --base <eval/base> --lora <eval/vjs_lora> --jepa_sub jepa_T=8_stride=2 \
      --metrics_sub pgml_metrics/metrics.jsonl --out_dir <B5> [--jepa_sign 1] [--min_valid 0.05]
입력: 두 폴더 모두 gen.py 출력 (list.csv, videos/), <jepa_sub>/scores.jsonl (measure.py), <metrics_sub> (b5_metrics.py).
출력 (--out_dir, 이름 앞 --prefix 기본 b5):
  <prefix>_pairs.csv   짝 한 줄: prompt_id, seed, 지표마다 base·lora·diff, pix_l1 (두 video 의 pixel 평균 |차이|, [0,1])
  <prefix>_table.csv   지표 한 줄: direction, n, mean_base, mean_lora, mean_diff, median_diff, n_up, n_down, n_better, sign_p, wilcoxon_p
  <prefix>_table.json  같은 표 + 짝 수·제외 기록
  <prefix>_table.png   지표마다 짝 차이 막대 (파랑 = 그 지표에서 나아짐, 빨강 = 나빠짐, 회색 = 방향 없음)
direction: +1 높을수록 좋음, −1 낮을수록 좋음, 0 방향 없음 (n_better 는 비움). JEPA-SCORE 의 방향은 --jepa_sign (B2 reward_sign; 기본 +1 = 설계 가정).
LPMC 계열 (lpmc_trans, pgml_trans, u_mag) 은 a2_physics 처럼 valid_frac < --min_valid 인 video 가 낀 짝을 뺌.
검정: 부호 검정 (b2_compare.sign_p, 0 차이는 뺌), Wilcoxon 부호 순위 (b2_pairs.wilcoxon_p). 다중 비교 보정 없음.
짝 확인 (2026-11-17 Codex r1): 짝의 prompt 본문이 다르면 멈춤; 두 쪽의 <jepa_sub>/condition.json·<metrics_sub 폴더>/condition.json 이
  (clip_error 말고) 다르면 멈춤. gate 는 양쪽 valid_frac 이 유한하고 ≥ min_valid 일 때만 통과 (NaN·누락 = 무효)."""
import argparse
import csv
import json
import math
import os
import statistics

from utils_local.jepa_reward.reward import read_scores
from utils_local.physical_aware.b2_compare import clean, sign_p
from utils_local.physical_aware.b2_pairs import wilcoxon_p
from utils_local.physical_aware.b5_metrics import read_done

# (key, 표 이름, direction, LPMC 유효성 gate)
METRICS = [("jepa_score", "JEPA-SCORE", None, False),
           ("lpmc_trans", "LPMC translation", -1, True), ("pgml_trans", "PGML translation", -1, True),
           ("u_mag", "Motion magnitude", 0, True), ("valid_frac", "Valid fraction", 0, False),
           ("clip_temp", "CLIP Temporal", 1, False), ("clip_text", "CLIP text score", 1, False)]


def fin(x):
    return isinstance(x, (int, float)) and math.isfinite(x)


def valid_ok(side, min_valid):
    """valid_frac 이 유한하고 ≥ min_valid 일 때만 유효 (NaN·None·누락 = 무효)."""
    v = side.get("valid_frac")
    return fin(v) and v >= min_valid


def gate_ok(p, gate, min_valid):
    return not gate or (valid_ok(p["base"], min_valid) and valid_ok(p["lora"], min_valid))


def check_conditions(dirs, subs):
    """dirs (base, arm …) 의 각 sub 폴더 condition.json 이 서로 같은지 (clip_error 는 뺌). 없거나 다르면 멈춤.
    생성 조건: 폴더의 gen_conf.json (gen.py) 이 모두 있으면 LoRA (lora_sha·rank) 말고 같은지도 봄 (옛 폴더는 없을 수 있음)."""
    gc = [os.path.join(d, "gen_conf.json") for d in dirs]
    if all(os.path.exists(c) for c in gc):
        js = [{k: v for k, v in json.load(open(c)).items() if k not in ("lora_sha", "rank", "legacy_adopted")} for c in gc]
        bad = [c for c, j in zip(gc, js) if j != js[0]]
        if bad:
            raise SystemExit(f"[b5] 생성 조건 (gen_conf.json, LoRA 말고) 이 다름: {gc[0]} vs {bad[0]}")
    for sub in subs:
        seen = None
        for d in dirs:
            c = os.path.join(d, sub, "condition.json")
            if not os.path.exists(c):
                raise SystemExit(f"[b5] 측정 조건 파일이 없음: {c} (같은 측정인지 확인 못 함)")
            j = {k: v for k, v in json.load(open(c)).items() if k != "clip_error"}
            if seen is None:
                seen = (d, j)
            elif j != seen[1]:
                diff = {k: (seen[1].get(k), j.get(k)) for k in set(j) | set(seen[1]) if seen[1].get(k) != j.get(k)}
                raise SystemExit(f"[b5] 측정 조건이 다름 ({sub}): {seen[0]} vs {d}: {diff}")


def pair_rows(base_list, lora_list, base_vals, lora_vals):
    """list.csv 두 개를 (prompt_id, seed) 로 짝지음 → [{prompt_id, seed, video_base, video_lora, base: {...}, lora: {...}}].
    짝의 prompt 본문이 다르면 (둘 다 prompt 열이 있을 때) 멈춤."""
    lo = {(r["prompt_id"], str(r["seed"])): r for r in lora_list}
    out = []
    for r in base_list:
        k = (r["prompt_id"], str(r["seed"]))
        if k in lo and r.get("prompt") is not None and lo[k].get("prompt") is not None and r["prompt"] != lo[k]["prompt"]:
            raise SystemExit(f"[b5] 짝 {k} 의 prompt 가 다름: {r['prompt']!r} vs {lo[k]['prompt']!r}")
        if k in lo:
            out.append({"prompt_id": k[0], "seed": k[1], "video_base": r["video"], "video_lora": lo[k]["video"],
                        "base": base_vals.get(r["video"], {}), "lora": lora_vals.get(lo[k]["video"], {})})
    return out


def summarize_metric(pairs, key, direction, gate=False, min_valid=0.05):
    """짝 차이 요약. gate: 어느 쪽이든 valid_frac < min_valid 면 그 짝을 뺌."""
    d, b, l, dropped = [], [], [], 0
    for p in pairs:
        xb, xl = p["base"].get(key), p["lora"].get(key)
        if not (fin(xb) and fin(xl)):
            continue
        if not gate_ok(p, gate, min_valid):
            dropped += 1; continue
        b.append(xb); l.append(xl); d.append(xl - xb)
    up, down = sum(x > 0 for x in d), sum(x < 0 for x in d)
    better = None if not direction else (up if direction > 0 else down)
    nan = float("nan")
    return {"direction": direction, "n": len(d), "n_dropped_invalid": dropped,
            "mean_base": statistics.fmean(b) if b else nan, "mean_lora": statistics.fmean(l) if l else nan,
            "mean_diff": statistics.fmean(d) if d else nan, "median_diff": statistics.median(d) if d else nan,
            "sd_diff": statistics.stdev(d) if len(d) > 1 else nan,
            "n_up": up, "n_down": down, "n_better": better, "sign_p": sign_p(up, up + down), "wilcoxon_p": wilcoxon_p(d)[0] if d else nan,
            "diffs": d}


def pix_l1(path_a, path_b, max_frames=0):
    from utils_local.physical_aware.b5_metrics import read_video
    a, b = read_video(path_a, max_frames), read_video(path_b, max_frames)
    n = min(len(a), len(b))
    return (a[:n] - b[:n]).abs().mean().item()


def plot(table, pairs, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = [k for k in table if table[k]["n"]]
    fig, axs = plt.subplots(2, (len(keys) + 1) // 2 or 1, figsize=(3.2 * ((len(keys) + 1) // 2 or 1), 6.4), squeeze=False)
    for ax in axs.flat:
        ax.axis("off")
    for ax, k in zip(axs.flat, keys):
        s = table[k]; d = s["diffs"]; ax.axis("on")
        col = ["#888888" if not s["direction"] else ("#2850c8" if x * s["direction"] > 0 else "#d23228") for x in d]
        ax.bar(range(len(d)), d, color=col); ax.axhline(0, color="k", lw=0.8)
        ax.set_title(f"{s['name']}\nmean {s['mean_diff']:.3g}, {s['n_up']}↑ {s['n_down']}↓, sign p {s['sign_p']:.3g}", fontsize=8)
        ax.set_xticks(range(len(d))); ax.set_xticklabels([p for p in s["ids"]], rotation=90, fontsize=6); ax.tick_params(labelsize=6)
    fig.suptitle("B5: VJS-LoRA − base per prompt (blue = better in that metric's direction)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True); ap.add_argument("--lora", required=True)
    ap.add_argument("--jepa_sub", required=True); ap.add_argument("--metrics_sub", default="pgml_metrics/metrics.jsonl")
    ap.add_argument("--out_dir", required=True); ap.add_argument("--prefix", default="b5")
    ap.add_argument("--jepa_sign", type=float, default=1.0); ap.add_argument("--min_valid", type=float, default=0.05)
    ap.add_argument("--max_frames", type=int, default=0, help="pix_l1 에 쓰는 앞 frame 수 (0 = 전부)")
    a = ap.parse_args(argv)
    from utils_local.jepa_reward.gen import check_ids
    check_ids([a.prefix], "--prefix")
    check_conditions([a.base, a.lora], [a.jepa_sub, os.path.dirname(a.metrics_sub)])
    vals = {}
    for side, d in (("base", a.base), ("lora", a.lora)):
        m = {k: dict(v) for k, v in read_done(os.path.join(d, a.metrics_sub)).items()}
        for k, s in read_scores(os.path.join(d, a.jepa_sub, "scores.jsonl")).items():
            m.setdefault(k, {})["jepa_score"] = s
        vals[side] = m
    bl = list(csv.DictReader(open(os.path.join(a.base, "list.csv"))))
    ll = list(csv.DictReader(open(os.path.join(a.lora, "list.csv"))))
    pairs = pair_rows(bl, ll, vals["base"], vals["lora"])
    for p in pairs:
        try:
            p["pix_l1"] = pix_l1(os.path.join(a.base, p["video_base"]), os.path.join(a.lora, p["video_lora"]), a.max_frames)
        except Exception as e:   # video 가 없으면 비움
            p["pix_l1"] = float("nan"); print(f"[b5_compare] pix_l1 {p['prompt_id']}: {e}")
    table = {}
    for key, name, direction, gate in METRICS:
        dr = (1 if a.jepa_sign >= 0 else -1) if direction is None else direction
        s = summarize_metric(pairs, key, dr, gate, a.min_valid)
        s["name"] = name
        s["ids"] = [p["prompt_id"] for p in pairs if fin(p["base"].get(key)) and fin(p["lora"].get(key)) and gate_ok(p, gate, a.min_valid)]
        table[key] = s
    px = [p["pix_l1"] for p in pairs if fin(p["pix_l1"])]
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, a.prefix)
    cols = ["prompt_id", "seed"] + [f"{k}_{s}" for k, *_ in METRICS for s in ("base", "lora", "diff")] + ["pix_l1"]
    with open(base + "_pairs.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(cols)
        for p in pairs:
            row = [p["prompt_id"], p["seed"]]
            for k, *_ in METRICS:
                xb, xl = p["base"].get(k), p["lora"].get(k)
                row += [f"{xb:.6g}" if fin(xb) else "", f"{xl:.6g}" if fin(xl) else "", f"{xl - xb:.6g}" if fin(xb) and fin(xl) else ""]
            row.append(f"{p['pix_l1']:.6g}" if fin(p["pix_l1"]) else "")
            w.writerow(row)
    tc = ["metric", "key", "direction", "n", "n_dropped_invalid", "mean_base", "mean_lora", "mean_diff", "median_diff", "sd_diff",
          "n_up", "n_down", "n_better", "sign_p", "wilcoxon_p"]
    with open(base + "_table.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(tc)
        for k, s in table.items():
            w.writerow([s["name"], k] + [("" if s[c] is None else f"{s[c]:.6g}" if isinstance(s[c], float) else s[c]) for c in tc[2:]])
    sig = [s["name"] for s in table.values() if fin(s["sign_p"]) and s["sign_p"] < 0.05]
    res = {"n_pairs": len(pairs), "n_measured": max((s["n"] for s in table.values()), default=0), "metrics": {k: {c: v for c, v in s.items() if c != "ids"} for k, s in table.items()},
           "pix_l1": {"n": len(px), "mean": statistics.fmean(px) if px else None, "min": min(px) if px else None, "max": max(px) if px else None},
           "sign_p_lt_0.05": sig, "jepa_sign": a.jepa_sign, "min_valid": a.min_valid,
           "note": "VJS-LoRA − base, 같은 prompt·seed 짝. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음."}
    json.dump(clean(res), open(base + "_table.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(table, pairs, base + "_table.png")
    for k, s in table.items():
        print(f"[b5_compare] {s['name']:<18} n={s['n']:>2} mean diff {s['mean_diff']:+.4g}  up {s['n_up']} down {s['n_down']}  "
              f"sign p {s['sign_p']:.3g}  wilcoxon p {s['wilcoxon_p']:.3g}")
    print(f"[b5_compare] pix_l1 mean {res['pix_l1']['mean']} -> {base}_{{pairs.csv,table.csv,table.json,table.png}}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
