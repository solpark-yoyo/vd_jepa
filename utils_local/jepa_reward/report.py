"""before/after 표·그림 (CPU): 같은 prompt·seed 의 생성 video 를 LoRA 전·후로 짝지어 JEPA-SCORE (B4 는 contrastive reward 도) 비교.
  출력 (--out_dir, 이름 앞 --prefix):
    <prefix>.csv   video 한 줄: video, prompt_id, seed, score_before, score_after, delta (+ contrastive: shuffle 전·후, reward 전·후, delta_reward)
    <prefix>.json  n, mean/median delta, 개선 (delta > 0) 수, 부호 검정 p, Wilcoxon p (b2_pairs 와 같은 함수), prompt 별 평균
    <prefix>.png   왼쪽: video 마다 before → after 선 (파랑 = 오름), 오른쪽: delta 막대
  판정 (B3·B4 의 '예/아니오') 은 하지 않음: online 은 prompt 2 × seed 2 라 code 확인용. 판정 기준은 shell 의 TODO_CRITERION.
  완전성 (2026-11-17): json 의 n_list (list.csv 의 video 수), missing (before·after (·shuffle) 점수가 하나라도 없거나 유한하지 않은 video)
    → shell 은 missing 이 있으면 '판단 불가'. --after_list 를 주면 before·after list 의 같은 video 가 같은 prompt_id·seed·prompt 인지,
    두 폴더의 gen_conf.json (있으면) 이 LoRA 말고 같은 생성 조건인지 확인하고 다르면 멈춤 (B4 가 B3 의 before 를 쓰므로)."""
import argparse
import csv
import json
import os

from utils_local.physical_aware.b2_compare import clean, sign_p
from utils_local.physical_aware.b2_pairs import wilcoxon_p
from utils_local.jepa_reward.gen import check_ids
from utils_local.jepa_reward.reward import read_scores


def summarize(d):
    import statistics
    k = sum(x > 0 for x in d); m = sum(x < 0 for x in d)
    return {"n": len(d), "n_up": k, "n_down": m, "mean_delta": statistics.fmean(d) if d else float("nan"),
            "median_delta": statistics.median(d) if d else float("nan"), "sign_p": sign_p(k, k + m), "wilcoxon_p": wilcoxon_p(d)[0]}


def check_pairing(before_list, after_list):
    """before·after list.csv 가 같은 video 를 같은 prompt_id·seed·prompt 로 만들었는지, gen_conf.json 이 LoRA 말고 같은지. 아니면 멈춤."""
    lb, la = list(csv.DictReader(open(before_list))), list(csv.DictReader(open(after_list)))
    b = {r["video"]: r for r in lb}
    a = {r["video"]: r for r in la}
    if len(b) != len(lb) or len(a) != len(la):
        raise SystemExit(f"[report] list.csv 에 같은 video 가 두 번 이상 ({before_list} / {after_list})")
    if set(b) != set(a):
        raise SystemExit(f"[report] before·after list 의 video 집합이 다름: before 만 {sorted(set(b) - set(a))[:3]}, after 만 {sorted(set(a) - set(b))[:3]}")
    key = lambda r: (r["prompt_id"], str(r["seed"]), r.get("prompt"))
    bad = [v for v in b if v in a and key(b[v]) != key(a[v])]
    if bad:
        raise SystemExit(f"[report] before·after 의 같은 video 가 다른 prompt·seed: {bad[:3]} ({before_list} / {after_list})")
    cb, ca = (os.path.join(os.path.dirname(os.path.abspath(x)), "gen_conf.json") for x in (before_list, after_list))
    if os.path.exists(cb) and os.path.exists(ca):
        drop = ("lora_sha", "rank")
        jb, ja = ({k: v for k, v in json.load(open(c)).items() if k not in drop} for c in (cb, ca))
        if jb != ja:
            raise SystemExit(f"[report] before·after 생성 조건이 다름: { {k: (jb.get(k), ja.get(k)) for k in set(jb) | set(ja) if jb.get(k) != ja.get(k)} }")


def check_measure(scores):
    """점수 파일들 (measure 출력 폴더의 scores.jsonl) 의 condition.json 이 같은 측정인지 (shuffle 판은 transform·transform_seed 를 뺌).
    다르면 멈춤 (예: B4 에서 MODEL_KEY·T·stride 를 바꿔 B3 의 before 점수와 섞이는 경우). condition.json 이 없으면 건너뜀."""
    seen = None
    for sp in scores:
        if not sp:
            continue
        c = os.path.join(os.path.dirname(os.path.abspath(sp)), "condition.json")
        if not os.path.exists(c):
            continue
        j = {k: v for k, v in json.load(open(c)).items() if k not in ("transform", "transform_seed")}
        if seen is None:
            seen = (c, j)
        elif j != seen[1]:
            raise SystemExit(f"[report] JEPA 측정 조건이 다름: {seen[0]} vs {c}: "
                             f"{ {k: (seen[1].get(k), j.get(k)) for k in set(j) | set(seen[1]) if seen[1].get(k) != j.get(k)} }")


def plot(rows, key_b, key_a, path, title, W=900, H=420):
    from PIL import Image, ImageDraw
    im = Image.new("RGB", (W, H), "white"); dr = ImageDraw.Draw(im)
    blue, red, grey, black = (40, 90, 200), (210, 50, 40), (150, 150, 150), (0, 0, 0)
    pad, mid = 50, W // 2
    if not rows:
        dr.text((pad, H // 2), "no video", fill=black); im.save(path); return
    vals = [r[key_b] for r in rows] + [r[key_a] for r in rows]
    lo, hi = min(vals), max(vals); hi = hi if hi > lo else lo + 1
    y = lambda v: H - pad - (v - lo) / (hi - lo) * (H - 2 * pad)
    x0, x1 = pad + 60, mid - 60
    dr.text((pad, 10), f"{title} per video (left: before LoRA, right: after)", fill=black)
    for xx, lab in ((x0, "before"), (x1, "after")):
        dr.line([(xx, pad), (xx, H - pad)], fill=grey); dr.text((xx - 20, H - pad + 8), lab, fill=black)
    dr.text((5, y(hi) - 6), f"{hi:.1f}", fill=black); dr.text((5, y(lo) - 6), f"{lo:.1f}", fill=black)
    for r in rows:
        d = r[key_a] - r[key_b]
        c = blue if d > 0 else red if d < 0 else grey
        a, b = y(r[key_b]), y(r[key_a])
        dr.line([(x0, a), (x1, b)], fill=c, width=2)
        dr.text((x1 + 6, b - 6), r["video"].split("/")[-1][:-4], fill=c)
    d = [r[key_a] - r[key_b] for r in rows]
    m = max(abs(v) for v in d) or 1.0
    bx0, bx1 = mid + pad, W - pad; zy = H / 2; sc = (H / 2 - pad) / m
    dr.text((mid + pad, 10), "delta = after - before", fill=black)
    dr.line([(bx0, zy), (bx1, zy)], fill=black)
    dr.text((mid + 5, zy - m * sc - 6), f"{m:.2f}", fill=black); dr.text((mid + 5, zy + m * sc - 6), f"{-m:.2f}", fill=black)
    bw = (bx1 - bx0) / len(d)
    for i, v in enumerate(d):
        xa = bx0 + i * bw + bw * 0.15; xb = bx0 + (i + 1) * bw - bw * 0.15
        dr.rectangle([xa, min(zy, zy - v * sc), max(xa + 1, xb), max(zy, zy - v * sc)], fill=blue if v > 0 else red)
    im.save(path)


def verdict(res, key="score", sign=1.0):
    """before_after.json → (판정, 한 줄). 개선 방향 = sign (B2 reward_sign 또는 학습 --sign; −1 이면 원점수 내림이 개선).
    예 = 점수 완전 (missing 0, n > 0) · sign·평균 delta > 0 · 개선 수 > 악화 수 · 양쪽 부호 검정 p < 0.05.
    누락·빈 표본 → '판단 불가'. (2026-11-17 Codex r1: 예전엔 sign 을 무시하고, 양쪽 p 만 봐서 한 개 큰 값이 끌어올린 평균도 '예' 였음)"""
    s = res.get(key) or {}
    d = 1 if float(sign) >= 0 else -1
    n, miss = s.get("n") or 0, res.get("n_missing") or 0
    if miss or n == 0:
        return "판단 불가", f"{key}: 점수 없는 video {miss} / {res.get('n_list', '?')} (n={n}) → 판정 안 함"
    better, worse = (s["n_up"], s["n_down"]) if d > 0 else (s["n_down"], s["n_up"])
    md, p = s.get("mean_delta"), s.get("sign_p")
    ok = md is not None and d * md > 0 and better > worse and p is not None and p < 0.05
    return ("예" if ok else "아니오",
            f"{key}: video {n} 중 개선 {better} 악화 {worse} (개선 방향 {'오름' if d > 0 else '내림'}, sign {d:+d}), "
            f"평균 delta {md if md is None else f'{md:.3f}'}, 부호 p {p}")


def verdict_cli(argv=None):
    """python -c 'from utils_local.jepa_reward.report import verdict_cli; verdict_cli()' <before_after.json> <key> <sign> → '판정<TAB>한 줄'."""
    import sys
    j, key, sign = (argv or sys.argv[1:])[:3]
    v, msg = verdict(json.load(open(j)), key, float(sign))
    print(f"{v}\t{msg}")


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", required=True, help="gen list.csv (before·after 같은 이름)")
    ap.add_argument("--before", required=True); ap.add_argument("--after", required=True)
    ap.add_argument("--before_shuffle", default=""); ap.add_argument("--after_shuffle", default="")
    ap.add_argument("--out_dir", required=True); ap.add_argument("--prefix", default="before_after")
    ap.add_argument("--after_list", default="", help="after 의 gen list.csv (주면 before list 와 짝·생성 조건 확인)")
    a = ap.parse_args(argv)
    check_ids([a.prefix], "--prefix")
    if a.after_list:
        check_pairing(a.list, a.after_list)
    check_measure([a.before, a.after, a.before_shuffle, a.after_shuffle])
    sb, sa = read_scores(a.before), read_scores(a.after)
    con = bool(a.before_shuffle and a.after_shuffle)
    hb, ha = (read_scores(a.before_shuffle), read_scores(a.after_shuffle)) if con else ({}, {})
    rows, missing, n_list = [], [], 0
    for r in csv.DictReader(open(a.list)):
        v = r["video"]; n_list += 1
        if v not in sb or v not in sa or (con and (v not in hb or v not in ha)):
            missing.append(v); continue
        row = {"video": v, "prompt_id": r["prompt_id"], "seed": r["seed"], "score_before": sb[v], "score_after": sa[v], "delta": sa[v] - sb[v]}
        if con:
            row.update(shuffle_before=hb[v], shuffle_after=ha[v], reward_before=sb[v] - hb[v], reward_after=sa[v] - ha[v],
                       delta_reward=(sa[v] - ha[v]) - (sb[v] - hb[v]))
        rows.append(row)
    os.makedirs(a.out_dir, exist_ok=True)
    base = os.path.join(a.out_dir, a.prefix)
    cols = list(rows[0]) if rows else ["video"]
    with open(base + ".csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({k: (f"{x:.6f}" if isinstance(x, float) else x) for k, x in r.items()})
    res = {"score": summarize([r["delta"] for r in rows]),
           "by_prompt": {p: summarize([r["delta"] for r in rows if r["prompt_id"] == p]) for p in sorted({r["prompt_id"] for r in rows})}}
    if con:
        res["contrastive_reward"] = summarize([r["delta_reward"] for r in rows])
    res.update(n_list=n_list, n_missing=len(missing), missing=missing)
    json.dump(clean(res), open(base + ".json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(rows, "score_before", "score_after", base + ".png", "JEPA-SCORE")
    if con:
        plot(rows, "reward_before", "reward_after", base + "_reward.png", "contrastive reward")
    s = res["score"]
    if missing:
        print(f"[report] 경고: 점수가 없거나 유한하지 않은 video {len(missing)} / {n_list}: {missing[:3]} (shell 판정은 '판단 불가')")
    print(f"[report] video {s['n']}: score 오름 {s['n_up']} 내림 {s['n_down']}, 평균 delta {s['mean_delta']:.3f} -> {base}.{{csv,json,png}}")


if __name__ == "__main__":
    main()
