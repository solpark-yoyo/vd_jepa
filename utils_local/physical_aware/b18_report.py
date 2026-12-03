"""B18 (vjs_contrastive) CPU 단계: VJS split · probe model 목록 · 표 · probe 의 positive/negative 나눔.

  split:  python -m utils_local.physical_aware.b18_report split --list <rw>/list.csv --scores <rw>/vjs/scores.jsonl --neg_q 0.1 --out <split.csv>
          [--scores_shuffle <rw>/vjs_shuffle/scores.jsonl  → 점수 = VJS − VJS(frame shuffle), score_kind temporal]
          → stem, video, score_kind, score, vjs, vjs_shuffle, rank (낮은 점수 = 1), label (아래 neg_q = neg, 나머지 pos) + .json 요약. n_neg = max(1, floor(neg_q·N + 0.5))
            (N 20 → 2). 같은 VJS 는 stem 이름 순. 점수 없는 clip 이 있으면 멈춤.
  models: python -m utils_local.physical_aware.b18_report models --lora "key|loss|label|path" … --out <models.csv>   (b17_probe 의 models.csv 꼴; 첫 줄 before)
  table:  python -m utils_local.physical_aware.b18_report table --arm "표시 이름=<method 폴더>@<평가 설정>" … --prompts <prompts.txt> --reference <reference.csv> --out <eval/B18_table>
          (arm 은 utils_local/common/wd_layout 로 eval/physical_aware/<bench>/<N>/·record/<prompt_name>/<N>/ 을 찾음; generation.txt 가 평가 설정과 다르면 멈춤.
           옛 꼴 "표시 이름=<eval_dir>" 도 받음.)
          → .csv .md .json. VideoREPA 평가 그대로 (evaluation/videophy/calculate_mean.py·VIDEOPHY2/calculate_mean.py):
            VideoPhy SA·PC = 점수 ≥ 0.5 비율, VideoPhy-2 SA·PC = 점수 ≥ 4 비율 (0–1, 소수 둘째 자리),
            범주별 (Solid-Solid · Solid-Fluid · Fluid-Fluid) VideoPhy SA·PC = reference.csv 의 states_of_matter 로 prompt 를 나눠 같은 ≥ 0.5 비율
            (VideoREPA Table 1 꼴; prompt 가 없는 범주는 n/a). caption → 범주는 정확히 같은 문자열 (calculate_mean.py 와 같음).
  probe:  python -m utils_local.physical_aware.b18_report probe --models <models.csv> --rows <rows 폴더> --split <split.csv> --out <eval/B18_probe_split>
          → b17_probe rows (unit 마다 L_FM) 를 positive·negative clip 으로 나눈 before → after 평균·Δ·낮아진 unit 수 (.csv .md .json).
쓰기는 모두 tmp → rename."""
import argparse
import csv
import json
import math
import os

from utils_local.jepa_reward.reward import read_scores

CATS = [("solid_solid", "Solid-Solid"), ("solid_fluid", "Solid-Fluid"), ("fluid_fluid", "Fluid-Fluid")]


def _wtext(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        f.write(text)
    os.replace(path + ".tmp", path)


def _wcsv(path, cols, rows):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader(); w.writerows(rows)
    os.replace(path + ".tmp", path)


# ------------------------------------------------------------------ split
def n_neg_of(n, q):
    """negative 수 = max(1, ceil(q·N)) (owner 2026-11-18: 아래 10 % 를 올림 → N 8 이면 1, 20 이면 2). 부동소수 오차 1e-9 는 버림."""
    return max(1, int(math.ceil(q * n - 1e-9)))


def check_list(rows, clips, n):
    """측정 목록의 stem 순서 = clip csv 앞 n 줄의 stem (학습 clip 과 같은 clip 의 점수인지)."""
    want = [os.path.splitext(os.path.basename(r["path"]))[0] for r in list(csv.DictReader(open(clips)))[:n]]
    got = [r["stem"] for r in rows]
    if got != want:
        raise SystemExit(f"[b18] 측정 목록 stem {got} ≠ clip csv 앞 {n} {want}")


def check_cond(scores, T, stride):
    """measure condition.json 이 window start · T · stride 인지 (B9 rw 와 같은 측정)."""
    p = os.path.join(os.path.dirname(os.path.abspath(scores)), "condition.json")
    if not os.path.exists(p):
        raise SystemExit(f"[b18] {p} 없음 (측정 조건을 모름)")
    c = json.load(open(p))
    if (c.get("window"), c.get("T"), c.get("stride")) != ("start", T, stride):
        raise SystemExit(f"[b18] {p}: window {c.get('window')} T {c.get('T')} stride {c.get('stride')} (start·{T}·{stride} 이어야 함)")


def make_split(lst, scores, q, out, scores_shuffle="", expect_clips="", expect_n=0, expect_T=0, expect_stride=0):
    """split 점수: scores_shuffle 없음 = Full VJS (score_kind vjs), 있음 = VJS − VJS(frame shuffle) (score_kind temporal; rw_weights 의 contrastive 와 같은 r).
    측정 조건 (condition.json) 은 rw_weights.check_measure 로 확인 (shuffle 은 transform shuffle, 나머지 같음)."""
    if not (0 < q < 1):
        raise SystemExit(f"[b18] --neg_q {q} (0 과 1 사이)")
    from utils_local.lora_train.rw_weights import check_measure
    kind = "temporal" if scores_shuffle else "vjs"
    check_measure(scores, scores_shuffle, "contrastive" if scores_shuffle else "score")
    sc, sh = read_scores(scores), (read_scores(scores_shuffle) if scores_shuffle else {})
    rows = list(csv.DictReader(open(lst)))
    if expect_clips:
        check_list(rows, expect_clips, expect_n or len(rows))
    if expect_T:
        for f in [scores] + ([scores_shuffle] if scores_shuffle else []):
            check_cond(f, expect_T, expect_stride)
    miss = [r["video"] for r in rows if r["video"] not in sc or (scores_shuffle and r["video"] not in sh)]
    if miss or not rows:
        raise SystemExit(f"[b18] 점수 없는 학습 clip {len(miss)} 개 (측정을 마저): {miss[:3]}")
    if len({r["stem"] for r in rows}) != len(rows):
        raise SystemExit("[b18] list 의 stem 이 겹침")
    val = {r["video"]: sc[r["video"]] - (sh[r["video"]] if scores_shuffle else 0.0) for r in rows}
    if not all(math.isfinite(v) for v in val.values()):
        raise SystemExit("[b18] 점수가 유한하지 않은 clip 이 있음")
    k = n_neg_of(len(rows), q)
    if k >= len(rows):
        raise SystemExit(f"[b18] negative {k} ≥ clip {len(rows)} (positive 가 없음)")
    order = sorted(rows, key=lambda r: (val[r["video"]], r["stem"]))
    rank = {r["stem"]: i + 1 for i, r in enumerate(order)}
    out_rows = [{"stem": r["stem"], "video": r["video"], "score_kind": kind, "score": f"{val[r['video']]:.6g}", "vjs": f"{sc[r['video']]:.6g}",
                 "vjs_shuffle": f"{sh[r['video']]:.6g}" if scores_shuffle else "", "rank": rank[r["stem"]],
                 "label": "neg" if rank[r["stem"]] <= k else "pos"} for r in rows]
    _wcsv(out, ["stem", "video", "score_kind", "score", "vjs", "vjs_shuffle", "rank", "label"], out_rows)
    neg = [r for r in out_rows if r["label"] == "neg"]
    pv = [val[r["video"]] for r in rows if rank[r["stem"]] > k]
    summ = {"n": len(rows), "score_kind": kind, "neg_q": q, "neg_rule": "max(1, ceil(q*N))", "n_neg": k, "n_pos": len(rows) - k,
            "neg": [{"stem": r["stem"], "score": float(r["score"]), "vjs": float(r["vjs"])} for r in neg],
            "pos_score_min": min(pv), "pos_score_max": max(pv), "pos_score_mean": sum(pv) / len(pv), "scores": scores, "scores_shuffle": scores_shuffle}
    _wtext(os.path.splitext(out)[0] + ".json", json.dumps(summ, indent=1))
    print(f"[b18] split ({kind}): clip {len(rows)} → neg {k} {[(x['stem'], x['score']) for x in summ['neg']]} | pos {len(rows) - k} "
          f"score {summ['pos_score_min']:.4g}–{summ['pos_score_max']:.4g} → {out}", flush=True)
    return out_rows


# ------------------------------------------------------------------ models (b17_probe 꼴)
def make_models(specs, out):
    rows = [{"key": "before", "loss": "before", "label": "Wan2.2 (LoRA 없음)", "setting": "-", "source": "-", "lora": "", "conf": ""}]
    for s in specs:
        key, loss, label, path = s.split("|", 3)
        if not os.path.isfile(path) or not os.path.isfile(path + ".json"):
            raise SystemExit(f"[b18] LoRA 없음 (학습이 안 끝남): {path}")
        rows.append({"key": key, "loss": loss, "label": label, "setting": "B18", "source": "B18", "lora": os.path.abspath(path),
                     "conf": os.path.abspath(os.path.join(os.path.dirname(path), "conf.json"))})
    if len({r["key"] for r in rows}) != len(rows):
        raise SystemExit("[b18] model key 가 겹침")
    _wcsv(out, ["key", "loss", "label", "setting", "source", "lora", "conf"], rows)
    print(f"[b18] probe model {len(rows)} 개 → {out}", flush=True)


# ------------------------------------------------------------------ table
RANGE = {"videophy": (0.0, 1.0), "videophy2": (0.0, 5.0)}          # VideoCon-Physics 확률 · VideoPhy-2 AutoRater 1–5 (파싱 실패 = 0; Codex r1)


def read_pv(path, bench):
    """per_video csv → {video: (caption, sa, pc)}. 점수가 유한하지 않거나 평가기 범위 밖이면 멈춤 (Codex r1)."""
    if not os.path.exists(path):
        return None
    lo, hi = RANGE[bench]
    out = {}
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            sa, pc = float(r["sa"]), float(r["pc"])
            if not all(math.isfinite(x) and lo <= x <= hi for x in (sa, pc)):
                raise SystemExit(f"[b18] {path}: {r['video']} 점수 {sa}, {pc} (유한·[{lo}, {hi}] 이어야 함)")
            out[r["video"]] = (r["caption"], sa, pc)
    return out


def frac(xs):
    return sum(xs) / len(xs) if xs else None


def f2(v):
    return "n/a" if v is None else f"{v:.2f}"


def record_of(eval_dir):
    """<결과>/eval/<…> → <결과>/record/<…> (마지막 /eval/ 를 /record/ 로)."""
    d = os.path.abspath(eval_dir)
    i = d.rfind(os.sep + "eval" + os.sep)
    if i < 0:
        raise SystemExit(f"[b18] {d}: 경로에 /eval/ 이 없음 (record 폴더를 모름)")
    return d[:i] + os.sep + "record" + os.sep + d[i + 6:]


def arm_dirs(d, need_record=True):
    """표의 arm → ({bench: eval 폴더}, record 폴더). 새 꼴 <method 폴더>@<평가 설정> 은 wd_layout 으로, 옛 꼴 <eval_dir> 은 그 폴더 하나
    (옛 꼴의 record 는 same_cond 에만 필요: need_record=False 면 None)."""
    mdir, sep, setting = d.rpartition("@")
    if not sep or not mdir or not setting or "/" in setting:
        return {"videophy": d, "videophy2": d}, record_of(d) if need_record else None
    from utils_local.common import wd_layout as W
    from utils_local.physical_aware.b14_report import need_same_gen
    need_same_gen(mdir, setting, "b18")
    return {b: W.eval_dir(mdir, b, setting) for b in ("videophy", "videophy2")}, W.record_dir(mdir, setting)


def fingerprint_path(rec, b):
    """평가기 지문: record/…/videophy/<bench>_fingerprint.json, 벤치마크별 평가 (physical_aware_eval) 면 record/…/<bench>/."""
    p = os.path.join(rec, "videophy", f"{b}_fingerprint.json")
    return p if os.path.isfile(p) else os.path.join(rec, b, f"{b}_fingerprint.json")


def same_cond(arms):
    """표의 모든 행이 같은 평가 조건인지: 생성 설정 (record/…/gen/gen_conf.json 의 b14_report.GEN_KEYS), (video, caption) 집합, 평가기 ckpt 지문
    (record/…/videophy/<bench>_fingerprint.json). 다르면 멈춤 (b14_report.same_cond 와 같은 비교, 폴더 깊이만 일반화)."""
    from utils_local.physical_aware.b14_report import GEN_KEYS
    ref = None
    for name, d in arms:
        ev, rec = arm_dirs(d)
        g = json.load(open(os.path.join(rec, "gen", "gen_conf.json")))
        if any(g.get(k) is None for k in GEN_KEYS):
            raise SystemExit(f"[b18] {rec}/gen/gen_conf.json: 비어 있는 키 {[k for k in GEN_KEYS if g.get(k) is None]}")
        c = {"gen": {k: g[k] for k in GEN_KEYS}}
        for b in ("videophy", "videophy2"):
            c[b + "_vc"] = sorted((r["video"], r["caption"]) for r in csv.DictReader(open(os.path.join(ev[b], f"{b}_per_video.csv"))))
            fpp = fingerprint_path(rec, b)
            fp = json.load(open(fpp)).get("ckpt") or {}
            if not (fp.get("path") and fp.get("files")):
                raise SystemExit(f"[b18] {fpp}: ckpt 지문 없음")
            c[b + "_ckpt"] = fp
        if ref is None:
            ref = (name, c)
        elif c != ref[1]:
            raise SystemExit(f"[b18] 평가 조건이 다름: {name} vs {ref[0]} ({[k for k in c if c[k] != ref[1][k]]})")
    print(f"[b18] 표의 {len(arms)} 행이 같은 평가 조건 (생성 설정·video·caption·평가기)", flush=True)


def make_table(arms, prompts, reference, out, n_expect=None, same=False):
    if same:
        same_cond(arms)
    from utils_local.jepa_reward.gen import read_prompts                 # 생성기와 같은 prompt 읽기 (# 주석·csv; Codex r1)
    caps = [p_ for _, p_ in read_prompts(prompts)]
    ref = {}
    for r in csv.DictReader(open(reference, encoding="utf-8")):
        ref.setdefault(r["caption"], r["states_of_matter"])
    cat_of = {c: ref.get(c) for c in caps}
    nocat = [c for c, v in cat_of.items() if v not in dict(CATS)]
    if nocat:
        raise SystemExit(f"[b18] reference.csv 에 범주가 없는 prompt: {nocat[:3]}")
    n_expect = n_expect or len(caps)
    res, rows = [], []
    for name, d in arms:
        ev, _ = arm_dirs(d, need_record=False)
        v1, v2 = read_pv(os.path.join(ev["videophy"], "videophy_per_video.csv"), "videophy"), read_pv(os.path.join(ev["videophy2"], "videophy2_per_video.csv"), "videophy2")
        if v1 is None or v2 is None:
            raise SystemExit(f"[b18] {name}: {ev['videophy']}·{ev['videophy2']} 에 videophy·videophy2 per_video csv 가 없음")
        for nm, v in (("videophy", v1), ("videophy2", v2)):
            if len(v) != n_expect or {c for c, _, _ in v.values()} != set(caps):
                raise SystemExit(f"[b18] {name} {nm}: video {len(v)} 개 (기대 {n_expect}) 또는 caption 이 prompt 목록과 다름")
        r = {"arm": name, "n": len(v1),
             "VideoPhy SA": frac([s >= 0.5 for _, s, _ in v1.values()]), "VideoPhy PC": frac([p >= 0.5 for _, _, p in v1.values()]),
             "VideoPhy-2 SA": frac([s >= 4 for _, s, _ in v2.values()]), "VideoPhy-2 PC": frac([p >= 4 for _, _, p in v2.values()])}
        for ck, cn in CATS:
            xs = [(s, p) for c, s, p in v1.values() if cat_of[c] == ck]
            r[f"{cn} n"] = len(xs)
            r[f"{cn} SA"] = frac([s >= 0.5 for s, _ in xs]); r[f"{cn} PC"] = frac([p >= 0.5 for _, p in xs])
        res.append(r)
    main_cols = ["VideoPhy SA", "VideoPhy PC", "VideoPhy-2 SA", "VideoPhy-2 PC"]
    cat_cols = [f"{cn} {m}" for _, cn in CATS for m in ("SA", "PC")]
    cols = ["arm", "n"] + main_cols + cat_cols
    hdr = {c: (c if c in ("arm", "n") else c + " ↑") for c in cols}
    rows = [{hdr[c]: (r[c] if c in ("arm", "n") else f2(r[c])) for c in cols} for r in res]
    _wcsv(out + ".csv", [hdr[c] for c in cols], rows)
    ncat = {cn: res[0][f"{cn} n"] for _, cn in CATS} if res else {}
    md = ["| arm | n | " + " | ".join(hdr[c] for c in main_cols) + " |", "|---|---|" + "---|" * len(main_cols)]
    md += [f"| {r['arm']} | {r['n']} | " + " | ".join(f2(r[c]) for c in main_cols) + " |" for r in res]
    md += ["", "범주별 (VideoPhy, VideoREPA Table 1 꼴; prompt 수 " + ", ".join(f"{k} {v}" for k, v in ncat.items()) + ")", "",
           "| arm | " + " | ".join(hdr[c] for c in cat_cols) + " |", "|---|" + "---|" * len(cat_cols)]
    md += [f"| {r['arm']} | " + " | ".join(f2(r[c]) for c in cat_cols) + " |" for r in res]
    md += ["", "VideoPhy SA·PC = 점수 ≥ 0.5 비율, VideoPhy-2 SA·PC = 점수 ≥ 4 비율 (VideoREPA evaluation calculate_mean.py), 0–1."]
    _wtext(out + ".md", "\n".join(md) + "\n")
    _wtext(out + ".json", json.dumps({"arms": res, "category_n": ncat, "prompts": prompts}, indent=1, ensure_ascii=False))
    print("\n".join(md), flush=True)
    return res


# ------------------------------------------------------------------ probe split
def make_probe_split(models, rows_dir, split, out):
    from utils_local.physical_aware.b17_probe import read_rows
    ms = list(csv.DictReader(open(models)))
    lab = {r["stem"]: r["label"] for r in csv.DictReader(open(split))}
    R = {m["key"]: read_rows(os.path.join(rows_dir, m["key"] + ".jsonl"), repair=False) for m in ms}
    B = R["before"]
    res = []
    for m in ms[1:]:
        A = R[m["key"]]
        if set(A) != set(B):
            raise SystemExit(f"[b18] probe unit 이 before 와 다름: {m['key']}")
        r = {"arm": m["label"], "key": m["key"]}
        for g in ("pos", "neg", "all"):
            ks = [u for u in B if g == "all" or lab.get(B[u]["clip"]) == g]
            if not ks:
                raise SystemExit(f"[b18] probe 에 {g} clip 이 없음")
            b = sum(B[u]["L_FM"] for u in ks) / len(ks); a = sum(A[u]["L_FM"] for u in ks) / len(ks)
            r.update({f"{g}_n": len(ks), f"{g}_before": b, f"{g}_after": a, f"{g}_delta": a - b,
                      f"{g}_lower": sum(A[u]["L_FM"] < B[u]["L_FM"] for u in ks)})
        r["delta_pos_minus_neg"] = r["pos_delta"] - r["neg_delta"]
        res.append(r)
    cols = list(res[0].keys())
    _wcsv(out + ".csv", cols, [{k: (f"{v:.6f}" if isinstance(v, float) else v) for k, v in r.items()} for r in res])
    md = ["| arm | L_FM positive ↓ before → after (Δ) | L_FM negative before → after (Δ) | Δ_pos − Δ_neg ↓ | 전체 before → after (Δ) |", "|---|---|---|---|---|"]
    for r in res:
        md.append(f"| {r['arm']} | {r['pos_before']:.4f} → {r['pos_after']:.4f} ({r['pos_delta']:+.4f}) | {r['neg_before']:.4f} → {r['neg_after']:.4f} "
                  f"({r['neg_delta']:+.4f}) | {r['delta_pos_minus_neg']:+.4f} | {r['all_before']:.4f} → {r['all_after']:.4f} ({r['all_delta']:+.4f}) |")
    _wtext(out + ".md", "\n".join(md) + "\n")
    _wtext(out + ".json", json.dumps(res, indent=1, ensure_ascii=False))
    print("\n".join(md), flush=True)
    return res


def main(argv=None):
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("split")
    s.add_argument("--list", required=True); s.add_argument("--scores", required=True); s.add_argument("--neg_q", type=float, default=0.1)
    s.add_argument("--scores_shuffle", default="", help="주면 점수 = VJS − VJS(frame shuffle) (temporal)")
    s.add_argument("--expect_clips", default="", help="주면 측정 목록 stem = 이 csv 앞 --expect_n 줄")
    s.add_argument("--expect_n", type=int, default=0)
    s.add_argument("--expect_T", type=int, default=0, help="주면 condition.json 이 window start · T · --expect_stride 인지")
    s.add_argument("--expect_stride", type=int, default=0)
    s.add_argument("--out", required=True)
    m = sp.add_parser("models")
    m.add_argument("--lora", action="append", required=True, help="key|loss|label|lora.safetensors 경로"); m.add_argument("--out", required=True)
    t = sp.add_parser("table")
    t.add_argument("--arm", action="append", required=True, help='"표시 이름=<method 폴더>@<평가 설정>" (옛 꼴 "표시 이름=<eval_dir>" 도 받음)'); t.add_argument("--prompts", required=True)
    t.add_argument("--reference", required=True); t.add_argument("--out", required=True)
    t.add_argument("--same", type=int, default=0, help="1 = 행끼리 생성 설정·video·caption·평가기가 같은지 먼저 확인")
    p = sp.add_parser("probe")
    p.add_argument("--models", required=True); p.add_argument("--rows", required=True); p.add_argument("--split", required=True); p.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "split":
        make_split(a.list, a.scores, a.neg_q, a.out, a.scores_shuffle, a.expect_clips, a.expect_n, a.expect_T, a.expect_stride)
    elif a.cmd == "models":
        make_models(a.lora, a.out)
    elif a.cmd == "table":
        make_table([tuple(x.strip() for x in s_.split("=", 1)) for s_ in a.arm], a.prompts, a.reference, a.out, same=bool(a.same))
    else:
        make_probe_split(a.models, a.rows, a.split, a.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
