"""Analysis of finished JEPA-SCORE runs (numpy only, no GPU; reads scores*.jsonl and sv/*.npy, starts nothing).

  python -m utils_local.jepa_score.analyze pairs --base <run> --variants <run> [<run> ...] [--control hflip]
  python -m utils_local.jepa_score.analyze reliability --a <run> --b <run>
  python -m utils_local.jepa_score.analyze nuisance --run <run> [--sample_csv <csv>]
  python -m utils_local.jepa_score.analyze floor --run <run> [--eps 1e-6]

pairs        the same clips under a transform against the base run: delta = score(variant) - score(base).
             Share of clips with delta < 0 and the median delta, each with a paired bootstrap 95 % interval;
             Wilcoxon signed-rank p (normal approximation, Holm over the variants that are not the control);
             median |delta| against the control's (hflip keeps the dynamics, so its |delta| is the noise floor).
reliability  two runs of the same clips under different conditions: Spearman rho, Kendall tau-b,
             overlap (Jaccard) of the top and of the bottom 10 %, |difference| against the spread over clips.
nuisance     what the score follows: Spearman rho with every covariate, and the 5-fold cross-validated R^2 of a
             linear fit on ranks for the pixel statistics alone and with the csv columns; residual of the pixel fit.
floor        how much the eps floor shapes the order: the score without the smallest singular value (the final
             LayerNorm makes one singular value zero by construction) against the full score.
Results are printed and written to --out (default: <run>/analysis).
"""
import argparse
import csv
import glob
import hashlib
import json
import math
import os
import sys

import numpy as np

from .measure import read_jsonl, sv_name

PIXEL = ["png_bpp", "frame_diff", "grad_mag", "luma"]  # per-clip pixel statistics written by measure.py
SKIP_COLS = {"rank", "video", "caption"}  # sample csv columns that are not covariates
N_BOOT = 10000


def load(run):
    """id -> record, for the videos of a run that have a score."""
    out = {}
    for p in sorted(glob.glob(os.path.join(run, "scores*.jsonl"))):
        for r in read_jsonl(p):
            if r.get("score") is not None:
                out[r["id"]] = r
    if not out:
        raise SystemExit(f"Error: no scores in {run}")
    return out


def rankdata(a):
    """Ranks from 1, ties get their average rank."""
    _, inv, cnt = np.unique(np.asarray(a, dtype=np.float64), return_inverse=True, return_counts=True)
    return (np.cumsum(cnt) - (cnt - 1) / 2.0)[inv]


def pearson(a, b):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    a, b = a - a.mean(), b - b.mean()
    d = math.sqrt(float((a * a).sum() * (b * b).sum()))
    return float((a * b).sum() / d) if d > 0 else float("nan")


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def kendall_tau_b(a, b, max_n=4000):
    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    if len(a) < 2 or len(a) > max_n:  # n^2 pairs in memory
        return float("nan")
    iu = np.triu_indices(len(a), 1)
    sa, sb = np.sign(a[:, None] - a[None, :])[iu], np.sign(b[:, None] - b[None, :])[iu]
    da, db = float((sa != 0).sum()), float((sb != 0).sum())
    return float((sa * sb).sum() / math.sqrt(da * db)) if da > 0 and db > 0 else float("nan")


def bootstrap_ci(x, stat, n_boot=N_BOOT, seed=0, level=0.95):
    """Percentile interval of stat over resampled clips (x holds one value per clip, so pairs stay together)."""
    x = np.asarray(x, dtype=np.float64)
    if len(x) < 2:
        return [float("nan"), float("nan")]
    rng = np.random.default_rng(seed)
    vals = np.concatenate([stat(x[rng.integers(0, len(x), size=(min(1000, n_boot - s), len(x)))], axis=1)
                           for s in range(0, n_boot, 1000)])
    return [float(v) for v in np.quantile(vals, [(1 - level) / 2, 1 - (1 - level) / 2])]


def wilcoxon_p(d):
    """Two-sided Wilcoxon signed-rank p (zeros dropped, normal approximation with tie and continuity correction).
    None when fewer than 10 non-zero differences are left (the approximation is not usable there)."""
    d = np.asarray(d, dtype=np.float64)
    d = d[d != 0]
    n = len(d)
    if n < 10:
        return None
    r = rankdata(np.abs(d))
    _, cnt = np.unique(np.abs(d), return_counts=True)
    var = n * (n + 1) * (2 * n + 1) / 24.0 - float((cnt ** 3 - cnt).sum()) / 48.0
    if var <= 0:
        return None
    z = max(0.0, abs(float(r[d > 0].sum()) - n * (n + 1) / 4.0) - 0.5) / math.sqrt(var)
    return float(math.erfc(z / math.sqrt(2.0)))


def holm(ps):
    """Holm-adjusted p values, in the input order (None stays None)."""
    order = sorted((i for i, p in enumerate(ps) if p is not None), key=lambda i: ps[i])
    out, prev = [None] * len(ps), 0.0
    for k, i in enumerate(order):
        prev = max(prev, min(1.0, (len(order) - k) * ps[i]))
        out[i] = prev
    return out


def write_json(path, obj):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(path + ".tmp", path)


def write_csv(path, header, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)
    os.replace(path + ".tmp", path)


def f4(v):
    return "-" if v is None or (isinstance(v, float) and math.isnan(v)) else f"{v:.4g}"


# ----------------------------------------------------------------------------------------------- pairs
def run_name(run, recs):
    names = {r.get("transform") for r in recs.values()} - {None}
    return names.pop() if len(names) == 1 else os.path.basename(os.path.normpath(run))


def cmd_pairs(a):
    base = load(a.base)
    out = a.out or os.path.join(a.base, "analysis")
    rows, table, names = {i: [r["score"]] for i, r in base.items()}, [], []
    for run in a.variants:
        recs = load(run)
        name = run_name(run, recs)
        if name in names:
            raise SystemExit(f"Error: two variant runs are both called '{name}'")
        names.append(name)
        ids = sorted(set(base) & set(recs))
        d = np.array([recs[i]["score"] - base[i]["score"] for i in ids], dtype=np.float64)
        for i in rows:
            rows[i] += [recs[i]["score"], recs[i]["score"] - base[i]["score"]] if i in recs else ["", ""]
        if not len(d):
            raise SystemExit(f"Error: {run} shares no video with the base run")
        table.append({"variant": name, "run": run, "n": len(d), "share_neg": float((d < 0).mean()),
                      "share_neg_ci": bootstrap_ci(d, lambda v, axis: (v < 0).mean(axis=axis)),
                      "median_delta": float(np.median(d)), "median_delta_ci": bootstrap_ci(d, np.median),
                      "median_abs_delta": float(np.median(np.abs(d))), "wilcoxon_p": wilcoxon_p(d)})
    ctrl = next((t for t in table if t["variant"] == a.control), None)
    tested = [t for t in table if t is not ctrl]
    for t, p in zip(tested, holm([t["wilcoxon_p"] for t in tested])):
        t["holm_p"] = p
    for t in table:
        t["abs_delta_over_control"] = (t["median_abs_delta"] / ctrl["median_abs_delta"]
                                       if ctrl and t is not ctrl and ctrl["median_abs_delta"] > 0 else None)
    sd = float(np.std([r["score"] for r in base.values()], ddof=1)) if len(base) > 1 else float("nan")
    print(f"[pairs] base {a.base}: {len(base)} videos, score SD over videos {f4(sd)}")
    print("[pairs] delta = score(variant) - score(base); share = fraction of videos with delta < 0; [..] = bootstrap 95 %")
    print("[pairs] variant | n | share delta<0 [95%] | median delta [95%] | median |delta| | / control | wilcoxon p | holm p")
    for t in table:
        print(f"[pairs] {t['variant']} | {t['n']} | {t['share_neg']:.3f} [{f4(t['share_neg_ci'][0])}, {f4(t['share_neg_ci'][1])}] | "
              f"{f4(t['median_delta'])} [{f4(t['median_delta_ci'][0])}, {f4(t['median_delta_ci'][1])}] | "
              f"{f4(t['median_abs_delta'])} | {f4(t['abs_delta_over_control'])} | {f4(t['wilcoxon_p'])} | {f4(t.get('holm_p'))}"
              + ("  (control)" if t is ctrl else ""))
    if any(t["n"] < 10 for t in table):
        print("[pairs] fewer than 10 videos: the numbers show that the path works, not an effect")
    write_csv(os.path.join(out, "pairs.csv"), ["id", "score_base"] + [f"{k}_{n}" for n in names for k in ("score", "delta")],
              [[i] + rows[i] for i in sorted(rows)])
    write_json(os.path.join(out, "pairs_summary.json"), {"base": a.base, "n_base": len(base), "score_sd": sd,
                                                         "control": a.control if ctrl else None, "variants": table})
    print(f"[pairs] -> {out}/pairs.csv, pairs_summary.json")
    return 0


# ----------------------------------------------------------------------------------------- reliability
def tail_overlap(ids, x, y, frac, top):
    k = max(1, int(round(len(ids) * frac)))
    pick = lambda v: {ids[j] for j in (np.argsort(-v if top else v, kind="mergesort")[:k])}  # noqa: E731
    sx, sy = pick(x), pick(y)
    return len(sx & sy) / len(sx | sy)


def cmd_reliability(a):
    ra, rb = load(a.a), load(a.b)
    ids = sorted(set(ra) & set(rb))
    if len(ids) < 2:
        raise SystemExit("Error: fewer than 2 common videos")
    x = np.array([ra[i]["score"] for i in ids], dtype=np.float64)
    y = np.array([rb[i]["score"] for i in ids], dtype=np.float64)
    d = np.abs(x - y)
    sd = float(np.std(x, ddof=1))
    worst = int(np.argmax(d))
    res = {"a": a.a, "b": a.b, "n": len(ids), "spearman": spearman(x, y), "kendall_tau_b": kendall_tau_b(x, y),
           "top10_jaccard": tail_overlap(ids, x, y, 0.1, True), "bottom10_jaccard": tail_overlap(ids, x, y, 0.1, False),
           "score_sd_a": sd, "max_abs_diff": float(d[worst]), "max_abs_diff_id": ids[worst],
           "median_abs_diff": float(np.median(d)), "max_abs_diff_over_sd": float(d[worst] / sd) if sd > 0 else None}
    print(f"[reliability] a {a.a}\n[reliability] b {a.b}\n[reliability] common videos {res['n']}")
    print(f"[reliability] Spearman rho {f4(res['spearman'])}  Kendall tau-b {f4(res['kendall_tau_b'])}  "
          f"top 10 % overlap {res['top10_jaccard']:.3f}  bottom 10 % overlap {res['bottom10_jaccard']:.3f}")
    print(f"[reliability] |a - b|: max {f4(res['max_abs_diff'])} ({res['max_abs_diff_id']}), median {f4(res['median_abs_diff'])}; "
          f"score SD over videos (a) {f4(sd)}; max / SD {f4(res['max_abs_diff_over_sd'])}")
    if len(ids) < 10:
        print("[reliability] fewer than 10 videos: rank numbers are not meaningful yet")
    out = a.out or os.path.join(a.a, "analysis")
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "reliability.jsonl"), "a") as f:
        f.write(json.dumps(res) + "\n")
    print(f"[reliability] -> {out}/reliability.jsonl (one line per comparison)")
    return 0


# -------------------------------------------------------------------------------------------- nuisance
def read_sample(path):
    """sample csv -> {video name: row} (also by base name, for runs whose ids carry a folder)."""
    by = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            v = (row.get("video") or "").strip()
            if v:
                by[v] = row
                by.setdefault(os.path.basename(v), row)
    return by


def covariates(recs, ids, sample, min_level=5):
    """-> (numeric {name: values with nan}, dummies {name: 0/1 values}). csv columns that are numbers for at least
    90 % of the videos are numeric; 'camera motion' gives one 0/1 column per level with at least min_level videos
    (the most frequent level is the reference and gets none)."""
    num = {k: np.array([recs[i].get(k, np.nan) if recs[i].get(k) is not None else np.nan for i in ids], dtype=np.float64)
           for k in PIXEL + ["emb_norm"]}
    dum = {}
    if sample:
        rows = [sample.get(i) or sample.get(os.path.basename(i)) or {} for i in ids]
        for col in sorted({c for r in rows for c in r} - SKIP_COLS):
            vals = []
            for r in rows:
                try:
                    vals.append(float(r.get(col, "")))
                except (TypeError, ValueError):
                    vals.append(np.nan)
            vals = np.array(vals, dtype=np.float64)
            if np.isfinite(vals).mean() >= 0.9:
                num[f"csv:{col}"] = vals
            elif col.strip().lower() == "camera motion":
                lev = [(r.get(col) or "").strip() or "(empty)" for r in rows]
                counts = sorted(((lev.count(v), v) for v in set(lev)), reverse=True)
                for c, v in counts[1:]:
                    if c >= min_level:
                        dum[f"csv:{col}={v}"] = np.array([1.0 if x == v else 0.0 for x in lev])
    return {k: v for k, v in num.items() if np.isfinite(v).sum() >= 3}, dum


def design(num, dum, names):
    cols = []
    for n in names:
        if n in num:
            v = np.where(np.isfinite(num[n]), num[n], np.nanmedian(num[n]))
            r = rankdata(v)
            sd = r.std()
            cols.append((r - r.mean()) / sd if sd > 0 else np.zeros_like(r))
        else:
            cols.append(dum[n])
    return np.column_stack([np.ones(len(cols[0]))] + cols)


def cv_r2(X, y, fold):
    """Out-of-fold R^2 of least squares (the baseline of every fold is the mean of its training part)."""
    res = tot = 0.0
    for k in sorted(set(fold.tolist())):
        tr, te = fold != k, fold == k
        if te.sum() == 0 or tr.sum() <= X.shape[1]:
            return float("nan")
        beta = np.linalg.lstsq(X[tr], y[tr], rcond=None)[0]
        res += float(((y[te] - X[te] @ beta) ** 2).sum())
        tot += float(((y[te] - y[tr].mean()) ** 2).sum())
    return 1.0 - res / tot if tot > 0 else float("nan")


def cmd_nuisance(a):
    recs = load(a.run)
    ids = sorted(recs)
    y_raw = np.array([recs[i]["score"] for i in ids], dtype=np.float64)
    sample = read_sample(a.sample_csv) if a.sample_csv else None
    if sample is not None:
        hit = sum(1 for i in ids if i in sample or os.path.basename(i) in sample)
        print(f"[nuisance] sample csv rows matched: {hit}/{len(ids)}")
    num, dum = covariates(recs, ids, sample)
    rho = {n: spearman(y_raw[np.isfinite(v)], v[np.isfinite(v)]) for n, v in num.items()}
    print(f"[nuisance] run {a.run}: {len(ids)} videos")
    print("[nuisance] covariate | n | Spearman rho with the score")
    for n in sorted(rho, key=lambda k: -abs(rho[k]) if not math.isnan(rho[k]) else 1.0):
        print(f"[nuisance] {n} | {int(np.isfinite(num[n]).sum())} | {f4(rho[n])}")
    y = rankdata(y_raw)
    y = (y - y.mean()) / (y.std() or 1.0)
    fold = np.array([int(hashlib.sha256(i.encode()).hexdigest()[:8], 16) % a.folds for i in ids])
    pixel = [n for n in PIXEL if n in num]
    sets = {"pixel": pixel, "pixel+csv": pixel + sorted(n for n in list(num) + list(dum) if n.startswith("csv:"))}
    r2 = {}
    for name, cols in sets.items():
        if not cols or (name != "pixel" and cols == pixel):
            continue
        r2[name] = {"covariates": cols, "cv_r2": cv_r2(design(num, dum, cols), y, fold)}
        print(f"[nuisance] {a.folds}-fold CV R^2 of the rank fit, {name} ({len(cols)} covariates): {f4(r2[name]['cv_r2'])}")
    out = a.out or os.path.join(a.run, "analysis")
    if pixel:
        X = design(num, dum, pixel)
        fit = X @ np.linalg.lstsq(X, y, rcond=None)[0]
        write_csv(os.path.join(out, "nuisance_residual.csv"), ["id", "score", "score_rank_z", "pixel_fit", "residual"],
                  [[i, y_raw[j], f"{y[j]:.6f}", f"{fit[j]:.6f}", f"{y[j] - fit[j]:.6f}"] for j, i in enumerate(ids)])
    if len(ids) < 10 * (len(pixel) + 1):
        print("[nuisance] few videos for this many covariates: the R^2 shows that the path works, not an effect")
    write_json(os.path.join(out, "nuisance.json"), {"run": a.run, "n": len(ids), "folds": a.folds, "spearman": rho, "cv_r2": r2})
    print(f"[nuisance] -> {out}/nuisance.json" + (", nuisance_residual.csv" if pixel else ""))
    return 0


# ----------------------------------------------------------------------------------------------- floor
def cmd_floor(a):
    recs = load(a.run)
    ids, full, drop, low, below = [], [], [], [], []
    for i in sorted(recs):
        p = os.path.join(a.run, "sv", sv_name(i))
        if not os.path.exists(p):
            continue
        sv = np.sort(np.load(p).astype(np.float64))  # ascending
        logs = np.log(np.maximum(sv, a.eps))
        ids.append(i)
        full.append(float(logs.sum()))
        drop.append(float(logs[1:].sum()))
        low.append(float(logs[0]))
        below.append(int((sv < a.eps).sum()))
    if len(ids) < 2:
        raise SystemExit(f"Error: fewer than 2 videos with singular values in {a.run}/sv")
    full, drop, low = np.array(full), np.array(drop), np.array(low)
    stored = np.array([recs[i]["score"] for i in ids], dtype=np.float64)
    hist = {str(k): int(sum(1 for b in below if b == k)) for k in sorted(set(below))}
    res = {"run": a.run, "n": len(ids), "eps": a.eps, "below_eps_histogram": hist,
           "spearman_full_vs_without_smallest": spearman(full, drop), "score_sd": float(np.std(full, ddof=1)),
           "smallest_log_min": float(low.min()), "smallest_log_max": float(low.max()), "smallest_log_sd": float(np.std(low, ddof=1)),
           "max_abs_stored_minus_recomputed": float(np.abs(stored - full).max())}
    print(f"[floor] run {a.run}: {res['n']} videos, eps {a.eps:g}, ln(eps) {math.log(a.eps):.3f}")
    print(f"[floor] singular values below eps per video (count of videos): {hist}")
    print(f"[floor] log of the smallest singular value after the floor: min {f4(res['smallest_log_min'])}, "
          f"max {f4(res['smallest_log_max'])}, SD {f4(res['smallest_log_sd'])}; score SD over videos {f4(res['score_sd'])}")
    print(f"[floor] Spearman rho, full score vs score without the smallest singular value: "
          f"{f4(res['spearman_full_vs_without_smallest'])}")
    print(f"[floor] max |stored score - score recomputed from sv/| {f4(res['max_abs_stored_minus_recomputed'])}")
    out = a.out or os.path.join(a.run, "analysis")
    write_json(os.path.join(out, "floor.json"), res)
    print(f"[floor] -> {out}/floor.json")
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("pairs")
    p.add_argument("--base", required=True, help="run folder of the unchanged clips")
    p.add_argument("--variants", required=True, nargs="+", help="run folders of the same clips under a transform")
    p.add_argument("--control", default="hflip", help="transform that keeps the dynamics (noise floor, not tested)")
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_pairs)
    p = sub.add_parser("reliability")
    p.add_argument("--a", required=True)
    p.add_argument("--b", required=True)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_reliability)
    p = sub.add_parser("nuisance")
    p.add_argument("--run", required=True)
    p.add_argument("--sample_csv", default="", help="sample csv of openvid_sample.py (adds the OpenVid csv columns)")
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_nuisance)
    p = sub.add_parser("floor")
    p.add_argument("--run", required=True)
    p.add_argument("--eps", type=float, default=1e-6)
    p.add_argument("--out", default="")
    p.set_defaults(fn=cmd_floor)
    a = ap.parse_args(argv)
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
