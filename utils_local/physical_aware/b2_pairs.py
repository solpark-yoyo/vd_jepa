"""B2 보조: 짝 (scene, pair) 단위 차이 표·짝 검정·그림 (CPU, 판정에 쓰지 않음; 판정은 b2_compare).
같은 scene·pair 의 타당 (k_Possible) 과 위반 (k_Impossible) 은 위반 전까지 같은 장면이므로 짝마다
  diff = score(타당) − score(위반)
를 적고, 짝 수가 작아도 (online 시험 2 짝) 결과 파일이 나온다.
  출력 (--out_dir, 이름 앞 --prefix 기본 B2_pairs):
    <prefix>.csv   짝 한 줄: scene, pair, condition, difficulty, video_possible, video_impossible, score_possible,
                   score_impossible, diff, in_window (--coverage 가 있을 때 1/0, 없으면 빈 칸)
    <prefix>.json  n_pairs, n_pos/n_neg/n_zero, mean/median/sd diff, 부호 검정 p, Wilcoxon 부호 순위 p
                   (짝 ≤ 25 정확, 넘으면 정규 근사·동순위 보정; 짝을 독립으로 본 값), pair_acc, condition 별 요약,
                   scene_sign_p·scene_wilcoxon_p (scene 마다 짝 diff 평균 하나 → scene 단위 검정; 같은 scene 두 짝의 상관을 피함)
    <prefix>.png   왼쪽: 짝마다 타당 → 위반 선 (파랑 = 타당 > 위반, 빨강 = 반대), 오른쪽: diff 막대 (정렬)
  사용: python -m utils_local.physical_aware.b2_pairs --list B1_list.csv --scores scores.jsonl --out_dir B2/ [--coverage cov.csv]
  다시 실행하면 같은 입력에서 같은 파일을 다시 씀 (수 초)."""
import argparse, csv, json, math, os, statistics

from utils_local.physical_aware.b2_compare import clean, sign_p


def read_scores(path, ids):
    rows = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # 끊긴 마지막 줄
        v = r.get("score")
        if r.get("id") in ids and v is not None and math.isfinite(v):
            rows[r["id"]] = float(v)
    return rows


def pairs_table(meta, score, inw=None):
    g = {}
    for vid, m in meta.items():
        if vid in score:
            g.setdefault((m["scene"], m.get("pair", "")), {})[m["label"]] = (vid, m)
    out = []
    for (sc, pr), x in sorted(g.items()):
        if "1" not in x or "0" not in x:
            continue
        (vp, m), (vi, _) = x["1"], x["0"]
        out.append({"scene": sc, "pair": pr, "condition": m["condition"], "difficulty": m["difficulty"],
                    "video_possible": vp, "video_impossible": vi, "score_possible": score[vp],
                    "score_impossible": score[vi], "diff": score[vp] - score[vi],
                    "in_window": "" if inw is None else int((sc, pr) in inw)})
    return out


def rank_abs(d):
    """0 이 아닌 |d| 의 평균 순위 (동순위 평균)."""
    order = sorted(range(len(d)), key=lambda i: abs(d[i]))
    r = [0.0] * len(d); i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and abs(d[order[j + 1]]) == abs(d[order[i]]):
            j += 1
        for k in range(i, j + 1):
            r[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return r


def wilcoxon_p(diffs, exact_max=25):
    """양쪽 Wilcoxon 부호 순위 p (0 차이는 뺌). n ≤ exact_max 면 정확 분포 (순위 ×2 정수 DP), 넘으면 정규 근사."""
    d = [x for x in diffs if x != 0]
    n = len(d)
    if n == 0:
        return float("nan"), 0.0
    r = rank_abs(d)
    wp = sum(ri for ri, x in zip(r, d) if x > 0)
    if n <= exact_max:
        r2 = [int(round(2 * ri)) for ri in r]
        tot = sum(r2); dist = [0] * (tot + 1); dist[0] = 1
        for v in r2:
            for s in range(tot, v - 1, -1):
                dist[s] += dist[s - v]
        w2 = int(round(2 * wp)); all_ = 2 ** n
        lo = sum(dist[: w2 + 1]) / all_; hi = sum(dist[w2:]) / all_
        return min(1.0, 2 * min(lo, hi)), wp
    mu = n * (n + 1) / 4
    ties = {}
    for ri in r:
        ties[ri] = ties.get(ri, 0) + 1
    var = n * (n + 1) * (2 * n + 1) / 24 - sum(t ** 3 - t for t in ties.values()) / 48
    if var <= 0:
        return float("nan"), wp
    z = (abs(wp - mu) - 0.5) / math.sqrt(var)
    return min(1.0, math.erfc(max(z, 0) / math.sqrt(2))), wp


def summarize(rows):
    """짝 단위 요약. sign_p·wilcoxon_p 는 짝을 독립으로 본 값 (같은 scene 의 두 짝이 상관이면 p 가 작게 나옴 → 보조);
    scene_* 는 scene 마다 짝 diff 평균 하나로 모은 뒤의 부호 검정·Wilcoxon (scene 단위 독립, 2026-11-17 Codex r1)."""
    d = [r["diff"] for r in rows]
    n = len(d); k = sum(x > 0 for x in d); m = sum(x < 0 for x in d)
    wp, w = wilcoxon_p(d)
    by = {}
    for r in rows:
        by.setdefault(r["scene"], []).append(r["diff"])
    sd = [statistics.fmean(v) for v in by.values()]
    sk = sum(x > 0 for x in sd); sm = sum(x < 0 for x in sd)
    swp, _ = wilcoxon_p(sd)
    return {"n_pairs": n, "n_pos": k, "n_neg": m, "n_zero": n - k - m,
            "mean_diff": statistics.fmean(d) if d else float("nan"),
            "median_diff": statistics.median(d) if d else float("nan"),
            "sd_diff": statistics.stdev(d) if n > 1 else float("nan"),
            "sign_p": sign_p(k, k + m), "wilcoxon_p": wp, "wilcoxon_w_pos": w,
            "pair_acc": (k + 0.5 * (n - k - m)) / n if n else float("nan"),
            "n_scenes": len(sd), "scene_n_pos": sk, "scene_n_neg": sm,
            "scene_sign_p": sign_p(sk, sk + sm), "scene_wilcoxon_p": swp}


def plot(rows, path, W=900, H=420):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
    blue, red, grey, black = (40, 90, 200), (210, 50, 40), (150, 150, 150), (0, 0, 0)
    pad, mid = 50, W // 2
    if not rows:
        dr.text((pad, H // 2), "no complete (possible, impossible) pair", fill=black); im.save(path); return
    vals = [r["score_possible"] for r in rows] + [r["score_impossible"] for r in rows]
    lo, hi = min(vals), max(vals); hi = hi if hi > lo else lo + 1
    y = lambda v: H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)
    x0, x1 = pad + 60, mid - 60
    dr.text((pad, 10), "JEPA-SCORE per pair (left: possible, right: impossible)", fill=black)
    for xx, lab in ((x0, "possible"), (x1, "impossible")):
        dr.line([(xx, pad), (xx, H - pad)], fill=grey); dr.text((xx - 25, H - pad + 8), lab, fill=black)
    dr.text((5, y(hi) - 6), f"{hi:.1f}", fill=black); dr.text((5, y(lo) - 6), f"{lo:.1f}", fill=black)
    for r in rows:
        c = blue if r["diff"] > 0 else red if r["diff"] < 0 else grey
        a, b = y(r["score_possible"]), y(r["score_impossible"])
        dr.line([(x0, a), (x1, b)], fill=c, width=2)
        for xx, yy in ((x0, a), (x1, b)):
            dr.ellipse([xx - 3, yy - 3, xx + 3, yy + 3], fill=c)
    d = sorted(r["diff"] for r in rows)
    m = max(abs(v) for v in d) or 1.0
    bx0, bx1 = mid + pad, W - pad; zy = H / 2; sc = (H / 2 - pad) / m
    dr.text((mid + pad, 10), "diff = possible - impossible (sorted)", fill=black)
    dr.line([(bx0, zy), (bx1, zy)], fill=black)
    dr.text((mid + 5, zy - 6), "0", fill=black); dr.text((mid + 5, zy - m * sc - 6), f"{m:.2f}", fill=black)
    dr.text((mid + 5, zy + m * sc - 6), f"{-m:.2f}", fill=black)
    bw = (bx1 - bx0) / len(d)
    for i, v in enumerate(d):
        xa = bx0 + i * bw + bw * 0.15; xb = bx0 + (i + 1) * bw - bw * 0.15
        dr.rectangle([xa, min(zy, zy - v * sc), max(xa + 1, xb), max(zy, zy - v * sc)], fill=blue if v > 0 else red)
    im.save(path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out_dir", required=True)
    ap.add_argument("--coverage", default="", help="b1_coverage csv (있으면 in_window 열과 window 안 짝만의 요약)")
    ap.add_argument("--prefix", default="B2_pairs")
    a = ap.parse_args()
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    score = read_scores(a.scores, set(meta))
    inw = None
    if a.coverage and os.path.exists(a.coverage):
        inw = {(r["scene"], r["pair"]) for r in csv.DictReader(open(a.coverage)) if r["in_window"] == "1"
               and r.get("possible") in meta and r.get("impossible") in meta}  # 같은 짝의 지금 video 인 줄만
    rows = pairs_table(meta, score, inw)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, a.prefix)
    cols = ["scene", "pair", "condition", "difficulty", "video_possible", "video_impossible", "score_possible",
            "score_impossible", "diff", "in_window"]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{r[k]:.6f}" if isinstance(r[k], float) else r[k]) for k in cols})
    res = summarize(rows)
    res["by_condition"] = {c: summarize([r for r in rows if r["condition"] == c]) for c in sorted({r["condition"] for r in rows})}
    if inw is not None:
        res["in_window_only"] = summarize([r for r in rows if r["in_window"] == 1])
    res.update(n_scored_videos=len(score), n_listed=len(meta), note="보조 (판정은 b2_compare 의 complete quartet 기준)")
    json.dump(clean(res), open(base + ".json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(rows, base + ".png")
    f = lambda v: "nan" if v != v else f"{v:.3g}"
    print(f"[b2_pairs] 짝 {res['n_pairs']}: 타당 > 위반 {res['n_pos']}, 반대 {res['n_neg']}, 평균 diff {f(res['mean_diff'])}, "
          f"부호 검정 p {f(res['sign_p'])}, Wilcoxon p {f(res['wilcoxon_p'])}; scene {res['n_scenes']} 단위 부호 p {f(res['scene_sign_p'])} "
          f"-> {base}.{{csv,json,png}}")


if __name__ == "__main__":
    main()
