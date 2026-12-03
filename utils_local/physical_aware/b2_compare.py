"""B2 판정: 같은 scene 안의 타당 (label 1) 대 위반 (label 0) JEPA-SCORE 비교 (CPU).
- 대상: score 가 유한한 video. 주 분석은 {1,2}_{Possible,Impossible} 네 video 가 모두 있는 scene (complete quartet) 만.
- scene 별 d = mean(score | 타당) − mean(score | 위반) → 양쪽 이항 부호 검정 p, 방향 = 다수 부호.
- video 단위 AUROC (score 로 타당을 가르는 정도, 0.5 = 무작위), 방향 = sign(AUROC − 0.5).
- 짝 (scene, pair) 단위 순위 정확도 P(score 타당 > score 위반) 와 scene bootstrap 95 % CI.
- 예 = p < alpha 이고 |AUROC − 0.5| ≥ min_gap 이고 두 방향이 같음. 그 방향이 reward 부호 (reward_sign) 가 된다
  [가정: 문턱은 plan book 의 제안값, M1 시작 전 사용자 확정].
- 보조 (판정에 쓰지 않음): 같은 짝 분석을 pixel 통계 (frame_diff, png_bpp, grad_mag, luma; scores.jsonl 에 있음) 에도,
  condition·difficulty 별 부호 비율, --coverage 가 있으면 위반 시점이 window 안인 짝만의 순위 정확도."""
import argparse, csv, json, math, os, random, sys
from math import comb

NUIS = ("frame_diff", "png_bpp", "grad_mag", "luma")


def auroc(pos, neg):
    s = sum((p > n) + 0.5 * (p == n) for p in pos for n in neg)
    return s / (len(pos) * len(neg)) if pos and neg else float("nan")


def sign_p(k, n):
    if n == 0:
        return float("nan")
    t = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n
    return min(1.0, 2 * t)


def mean(x):
    return sum(x) / len(x)


def scene_d(by, key):
    """by: scene → {"1": [rows], "0": [rows]} → [(scene, d)] for scenes with both labels."""
    return [(s, mean([r[key] for r in x["1"]]) - mean([r[key] for r in x["0"]])) for s, x in by.items() if x["1"] and x["0"]]


def sign_summary(ds):
    k = sum(d > 0 for _, d in ds); n = sum(d != 0 for _, d in ds)
    return {"n_scene": len(ds), "pos_scene": k, "nonzero": n, "sign_p": sign_p(k, n), "pos_rate": k / n if n else float("nan")}


def pair_stats(byc, key, n_boot, seed):
    """짝 (scene, pair) 단위 P(key 타당 > key 위반) 와 scene bootstrap 95 % CI → (acc, [lo, hi], 짝 수)."""
    hits = {}
    for s, x in byc.items():
        pp = {r["pair"]: r[key] for r in x["1"]}; qq = {r["pair"]: r[key] for r in x["0"]}
        h = [1.0 if pp[k] > qq[k] else 0.5 if pp[k] == qq[k] else 0.0 for k in pp if k in qq]
        if h:
            hits[s] = h
    n = sum(map(len, hits.values()))
    if not n:
        return float("nan"), [float("nan")] * 2, 0
    acc = sum(map(sum, hits.values())) / n
    rng = random.Random(seed); sl = sorted(hits); boot = []
    for _ in range(n_boot):
        pick = [hits[rng.choice(sl)] for _ in sl]
        boot.append(sum(map(sum, pick)) / sum(map(len, pick)))
    boot.sort()
    ci = [boot[int(0.025 * len(boot))], boot[int(0.975 * len(boot)) - 1]] if boot else [float("nan")] * 2
    return acc, ci, n


def clean(v):
    """NaN·inf → null (JSON 표준, allow_nan=False 로 씀)."""
    if isinstance(v, float):
        return v if math.isfinite(v) else None
    if isinstance(v, dict):
        return {k: clean(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [clean(x) for x in v]
    return v


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True); ap.add_argument("--scores", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--coverage", default="", help="b1_coverage csv (있으면 window 안 짝만의 정확도도)")
    ap.add_argument("--alpha", type=float, default=0.05); ap.add_argument("--min_gap", type=float, default=0.1)
    ap.add_argument("--n_boot", type=int, default=2000); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    rows = {}
    for line in open(a.scores):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue  # 끊긴 마지막 줄
        v = r.get("score")
        if r.get("id") in meta and v is not None and math.isfinite(v):
            rows[r["id"]] = r
    n_listed = sum(1 for _ in meta)
    by = {}
    for vid, r in rows.items():
        m = meta[vid]
        by.setdefault(m["scene"], {"1": [], "0": []})[m["label"]].append(dict(r, pair=m.get("pair", ""), condition=m["condition"],
                                                                                difficulty=m["difficulty"]))
    # complete quartet = 정확히 {1,2} × {타당, 위반} 네 identity 가 모두 유한 score (review round 2)
    quartet = {("1", "1"), ("1", "0"), ("2", "1"), ("2", "0")}
    complete = {s for s, x in by.items()
                if sorted((r["pair"], lab) for lab in ("1", "0") for r in x[lab]) == sorted(quartet)}
    byc = {s: by[s] for s in complete}
    ds = scene_d(byc, "score"); st = sign_summary(ds)
    pos = [r["score"] for s in complete for r in byc[s]["1"]]
    neg = [r["score"] for s in complete for r in byc[s]["0"]]
    au = auroc(pos, neg)
    if not complete:  # 판정할 scene 이 없음 = 실험 결과가 아니라 평가 실패 (review code round 1)
        out = {"verdict": "판단 불가", "summary": f"complete quartet 0 개 (score 있는 video {len(rows)}/{n_listed})",
               "n_scene_complete": 0, "n_scene_any": len(by), "n_scored": len(rows), "n_listed": n_listed, "reward_sign": 0}
        json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1, allow_nan=False)
        print(out["summary"]); sys.exit(6)
    acc, ci, npairs = pair_stats(byc, "score", a.n_boot, a.seed)
    dir_sign = 0 if st["nonzero"] == 0 else (1 if st["pos_scene"] * 2 > st["nonzero"] else -1 if st["pos_scene"] * 2 < st["nonzero"] else 0)
    dir_au = 0 if math.isnan(au) else (1 if au > 0.5 else -1 if au < 0.5 else 0)
    agree = dir_sign != 0 and dir_sign == dir_au
    eps = 1e-12  # |AUROC − 0.5| ≥ min_gap 을 경계값 그대로 (0.6 − 0.5 = 0.0999… 문제)
    far = au >= 0.5 + a.min_gap - eps or au <= 0.5 - a.min_gap + eps
    yes = bool(st["sign_p"] < a.alpha and far and agree)
    # 보조 (판정에 안 씀)
    nuis = {}
    for k in NUIS:
        if all(k in r and r[k] is not None for x in byc.values() for g in x.values() for r in g):
            pa, pci, _ = pair_stats(byc, k, a.n_boot, a.seed)
            nuis[k] = dict(sign_summary(scene_d(byc, k)), pair_acc=pa, pair_acc_ci95=pci)
    cond = {}
    for sc, d in ds:
        c = byc[sc]["1"][0]["condition"]; cond.setdefault(c, []).append(d)
    by_cond = {c: sign_summary([(None, d) for d in v]) for c, v in cond.items()}
    cov = None
    if a.coverage and os.path.exists(a.coverage):
        inw = {(r["scene"], r["pair"]) for r in csv.DictReader(open(a.coverage)) if r["in_window"] == "1"
               and r.get("possible") in meta and r.get("impossible") in meta}  # 같은 짝의 지금 video 인 줄만
        sub = {sc: {lab: [r for r in g if (sc, r["pair"]) in inw] for lab, g in x.items()} for sc, x in byc.items()}
        pa, pci, n_in = pair_stats(sub, "score", a.n_boot, a.seed)
        cov = {"pairs_in_window": n_in, "pair_acc_in_window": pa, "pair_acc_in_window_ci95": pci}
    summary = (f"complete scene {len(complete)} 중 타당 > 위반 {st['pos_scene']} (부호 검정 p={st['sign_p']:.3g}), "
               f"AUROC {au:.3f}, 짝 순위 정확도 {acc:.3f} [{ci[0]:.3f}, {ci[1]:.3f}], 방향 {'일치' if agree else '불일치'} "
               f"(video 타당 {len(pos)} · 위반 {len(neg)}, score 있는 video {len(rows)}/{n_listed})")
    out = {"verdict": "예" if yes else "아니오", "summary": summary, "n_scene_complete": len(complete), "n_scene_any": len(by),
           "pos_scene": st["pos_scene"], "nonzero_scene": st["nonzero"], "sign_p": st["sign_p"], "auroc": au,
           "direction_sign_test": dir_sign, "direction_auroc": dir_au, "directions_agree": agree,
           "reward_sign": dir_sign if yes else 0, "pair_acc": acc, "pair_acc_ci95": ci, "n_pairs": npairs,
           "n_pos": len(pos), "n_neg": len(neg), "n_scored": len(rows), "n_listed": n_listed,
           "thresholds": {"alpha": a.alpha, "min_gap": a.min_gap},
           "aux": {"nuisance_paired": nuis, "by_condition": by_cond, "coverage": cov}}
    json.dump(clean(out), open(a.out, "w"), ensure_ascii=False, indent=1, allow_nan=False)
    print(summary)


if __name__ == "__main__":
    main()
