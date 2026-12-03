"""B10 (CPU): 근사 VJS 개선 — js_gd 근사 arm (b10_approx) 이 B7 기준을 넘는지, 같은 B7 의 40 video·정확 VJS 로 판정.

  python -m utils_local.physical_aware.b10_report --list <B7>/B6_list_Main.csv --exact <B7>/exact/<TAG>/scores.jsonl \
      --exact_sv_dir <B7>/exact/<TAG>/sv --exact_timing <B7>/exact/<TAG>/timing.csv --record_dir <B10>/record \
      --arms js_k3_p2_q2_fd1e-4,… --b7_approx_dir <B7>/B6_approx/<TAG> --b7_ks 3 --eval_dir <B10>/eval --name B10

B7 결과는 읽기만 (정확 score·σ·근사 k=3 은 다시 재지 않음). 줄 (method) 의 종류:
  arm     B10 에서 잰 js_gd arm (record/<arm>/scores.jsonl) — 판정 대상 (40 video 가 다 있을 때만)
  b7_ref  B7 의 근사 (b7_k<k>_q1_eps1e-3 = B6_approx/<TAG>/k=<k>, p 2 q 1 eps_fd 1e-3) — 비교용, 판정 대상 아님
  topk_baseline  정확 top-k 기준선 (rSVD 가 완벽할 때의 값): 정확 σ (sv/*.npy) 의 위 k 개 Σ log σ_i (k ∈ --oracle_ks; 1024 = 정확
          그대로; CPU 만). rSVD 의 σ̂_i ≤ σ_i 라 점수 하나하나는 이 값 이하지만, 순위·짝 방향 지표 (Spearman·일치율) 의 상한은 아님.
기준 (B7 과 같음, 미리 정함): (a) 타당 안 Spearman (근사 대 정확) ≥ min_rho (b) 짝 방향 일치율 ≥ min_agree — 목록의 모든 짝,
  부호 −1/0/+1 비교, 분모 = 목록의 짝 수 (동률도 셈, 없는 짝은 불일치) (c) 경향 결론 (짝 부호 검정 p<alpha 여부 + 평균 짝 diff 방향) 이
  정확과 같음. 정확·arm 이 목록의 모든 video·짝에 유한 score 를 갖지 않으면 그 arm 은 판단 불가. verdict = 어떤 arm 이 예면 예,
  아니면 판단 불가 arm 이 있으면 판단 불가, 아니면 아니오. 비교 전에 B7 정확·근사의 condition.json 이 지금 조건과 같은지 확인 (다르면 exit 3).
시간: 같은 batch 로 잰, 정확과 arm 모두에 있는 목록 video (id 마다 한 줄, 마지막 줄) 만으로 평균·speedup.
scene 정규화 (사후, 후보 3): video 마다 scene (quartet) 평균을 뺀 값 (scene 안 상대값) 과 scene 안 표준화 값으로 Spearman 을 다시 셈.
  짝 diff 는 같은 scene 안 차이라 평균을 빼도 그대로 → (b)(c) 는 바뀌지 않고 (a) 만 바뀜 → (a') = scene 평균 뺀 타당 안 Spearman.
  보조: 짝 diff Spearman (근사 짝 diff 대 정확 짝 diff, 20 짝).
출력 <eval_dir>/: <name>_table.{csv,json} (모든 줄 + criterion + summary + verdict), <name>_oracle_topk.{csv,png} (정확 top-k 기준선),
  <name>.png (정확 대 arm 산점도: 원값·scene 평균 뺀 값), <name>_pairdiff.png, <name>_hist.png, <name>_hist_scene_centered.png.
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

from utils_local.physical_aware.b2_compare import auroc, clean
from utils_local.physical_aware.b6_report import direction, group_stats, read_jsonl, spearman, sv_name, timing_at
from utils_local.physical_aware.b7_report import (cohen_kappa, common_timing_hw, completeness, cond_diff, expected_pairs, fin,
                                                  kendall_tau_b, pair_diffs, plot_pairs, read_timing_hw, scene_residual, sgn, trend_call)

ORACLE_KS = "3,9,16,32,64,128,256,512,768,1024"


def scene_standardized(ids, meta, s):
    """scene 마다 (s − 평균) / 표준편차 (scene 안 값이 하나거나 모두 같으면 0)."""
    by = {}
    for i in ids:
        by.setdefault(meta[i]["scene"], []).append(s[i])
    mu = {k: statistics.fmean(v) for k, v in by.items()}
    sd = {k: (statistics.pstdev(v) if len(v) > 1 else 0.0) for k, v in by.items()}
    return {i: (s[i] - mu[meta[i]["scene"]]) / sd[meta[i]["scene"]] if sd[meta[i]["scene"]] > 0 else 0.0 for i in ids}


def evaluate(meta, ex, sc, alpha=0.05, min_rho=0.8, min_agree=0.8):
    """정확 ex 대 근사 sc (둘 다 {video: float}) → 경향·짝·순서·scene 정규화 지표와 판정 (a)(b)(c)·(a').
    정확·근사 어느 쪽이든 목록의 video·짝이 빠지면 (비유한 포함) verdict 는 판단 불가."""
    ex = {i: v for i, v in ex.items() if i in meta and fin(v)}
    sc = {i: v for i, v in sc.items() if i in meta and fin(v)}
    exp = expected_pairs(meta)
    r = dict(group_stats(meta, sc))
    pos = [sc[i] for i in sc if meta[i]["label"] == "1"]; neg = [sc[i] for i in sc if meta[i]["label"] == "0"]
    r["mean_possible"] = statistics.fmean(pos) if pos else float("nan")
    r["mean_impossible"] = statistics.fmean(neg) if neg else float("nan")
    r["direction"] = direction(r)
    r["trend_significant"], r["trend_direction"] = trend_call(r, alpha)
    pe, pa = pair_diffs(meta, ex), pair_diffs(meta, sc)
    # 목록의 모든 짝, 부호 −1/0/+1 (동률도 셈); 한쪽에 없는 짝은 불일치로 셈 (그때 verdict 는 어차피 판단 불가); 분모 = 목록의 짝 수
    xa = [sgn(pe[q]) if q in pe else None for q in exp]; ya = [sgn(pa[q]) if q in pa else None for q in exp]
    r["pair_direction_n"] = len(exp)
    r["pair_direction_agreement"] = (sum(u is not None and u == v for u, v in zip(xa, ya)) / len(exp)) if exp else float("nan")
    both = [(u, v) for u, v in zip(xa, ya) if u is not None and v is not None]
    r["pair_direction_kappa"] = cohen_kappa([u for u, _ in both], [v for _, v in both])
    com = [q for q in exp if q in pe and q in pa]
    r["pair_diff_spearman"] = spearman([pe[q] for q in com], [pa[q] for q in com]) if len(com) > 1 else float("nan")
    r["pair_diffs"] = {f"{q[0]}#{q[1]}": d for q, d in sorted(pa.items())}
    for grp, lab in (("possible", "1"), ("impossible", "0"), ("all", None)):
        ids = [i for i in meta if i in sc and i in ex and (lab is None or meta[i]["label"] == lab)]
        x = [ex[i] for i in ids]; y = [sc[i] for i in ids]
        r[f"spearman_{grp}"] = spearman(x, y) if len(ids) > 1 else float("nan")
        r[f"kendall_{grp}"] = kendall_tau_b(x, y) if len(ids) > 1 else float("nan")
    ids = [i for i in meta if i in sc and i in ex]
    rx, ry = scene_residual(ids, meta, ex), scene_residual(ids, meta, sc)   # scene 평균은 40 video 전체 (타당·위반 함께) 로
    zx, zy = scene_standardized(ids, meta, ex), scene_standardized(ids, meta, sc)
    for grp, lab in (("possible", "1"), ("impossible", "0"), ("all", None)):
        g = [i for i in ids if lab is None or meta[i]["label"] == lab]
        r[f"spearman_scene_centered_{grp}"] = spearman([rx[i] for i in g], [ry[i] for i in g]) if len(g) > 1 else float("nan")
        r[f"spearman_scene_std_{grp}"] = spearman([zx[i] for i in g], [zy[i] for i in g]) if len(g) > 1 else float("nan")
    ok = lambda v, t: v is not None and not math.isnan(v) and v >= t
    fs, fd = full_trend(meta, ex, alpha)
    r["a_pass"] = ok(r["spearman_possible"], min_rho)
    r["b_pass"] = ok(r["pair_direction_agreement"], min_agree)
    r["c_pass"] = r["trend_significant"] == fs and r["trend_direction"] == fd
    ce, ca = completeness(meta, ex, exp), completeness(meta, sc, exp)
    r["completeness_exact"], r["completeness"] = ce, ca
    r["n_videos"] = ca["n_scored"]
    r["complete"] = ce["complete"] and ca["complete"]
    r["a_scene_pass"] = ok(r["spearman_scene_centered_possible"], min_rho)
    if r["complete"]:
        r["verdict"] = "예" if r["a_pass"] and r["b_pass"] and r["c_pass"] else "아니오"
        r["verdict_scene_norm"] = "예" if r["a_scene_pass"] and r["b_pass"] and r["c_pass"] else "아니오"
    else:
        r["verdict"] = r["verdict_scene_norm"] = "판단 불가"
    return r


def full_trend(meta, ex, alpha=0.05):
    g = group_stats(meta, ex)
    return trend_call(g, alpha)


def oracle_scores(meta, sv_dir, ks, eps=1e-8):
    """정확 σ 의 위 k 개 Σ log max(σ, eps) (eps = arm 의 log 전 σ 하한, b10_approx.EPS — "rSVD 가 완벽할 때의 값").
    {k: {video: 값}}; sv 가 없는 video 는 빠짐."""
    import numpy as np
    out = {k: {} for k in ks}
    for v in meta:
        p = os.path.join(sv_dir, sv_name(v))
        if not os.path.exists(p):
            continue
        s = np.sort(np.load(p).astype(np.float64))[::-1]
        ls = np.log(np.clip(s, eps, None))
        cs = np.cumsum(ls)
        for k in ks:
            out[k][v] = float(cs[min(k, len(cs)) - 1])
    return out


def arm_timing(d, bs, ex_tm, ids):
    """arm 의 timing.csv (id 마다 마지막 줄, 칸이 다 찬 줄만) 와 정확의 timing 에서 batch bs 로 잰 공통 목록 video 만 →
    (arm 시간·VRAM, 정확 시간·VRAM, 공통 수). gradient 시간은 grad_timing.csv 의 칸이 다 찬 줄 (id 마다 마지막)."""
    tm = read_timing_hw([os.path.join(d, "timing.csv")])
    (sa, se), n, hw = common_timing_hw([tm, ex_tm], ids, bs)   # 같은 batch·같은 하드웨어 (device|gpu) 로 잰 공통 video 만
    t, v, _ = timing_at(sa, bs); et, ev, _ = timing_at(se, bs)
    g = os.path.join(d, "grad_timing.csv")
    gt = gv = float("nan"); gn = 0
    if os.path.exists(g):
        from utils_local.physical_aware.b10_approx import grad_row_ok
        rows = {r["id"]: (float(r["grad_s"]), float(r["peak_vram_mib"])) for r in csv.DictReader(open(g)) if grad_row_ok(r)}
        if rows:
            gt = statistics.fmean(x for x, _ in rows.values()); gv = max(y for _, y in rows.values()); gn = len(rows)
    return {"time_s_per_video": t, "peak_vram_mib": v, "n_timed": n, "timing_hw": hw, "exact_time_s_same_ids": et, "exact_peak_vram_mib_same_ids": ev,
            "speedup_vs_exact": et / t if n and t and fin(t) and fin(et) else float("nan"),
            "grad_s_per_video": gt, "grad_peak_vram_mib": gv, "n_grad": gn}


def load_json(path):
    return json.load(open(path)) if os.path.exists(path) else None


def same_path(x, y):
    return bool(x) and bool(y) and os.path.realpath(x) == os.path.realpath(y)


def list_ids(path):
    return [r["video"] for r in csv.DictReader(open(path))]


def exact_condition(a):
    """지금 조건으로 measure 를 돌렸을 때의 condition.json 전체 (measure.condition_of; B7 정확과 같은 함수)."""
    from utils_local.jepa_score import measure as M
    return M.condition_of(M.parse(["--data_root", a.data_root or ".", "--model_key", a.model_key, "--out", ".", "--T", str(a.T),
                                   "--fps", str(a.fps), "--window", a.window]))


def check_b7(a):
    """B7 정확·근사가 지금 조건과 같은가 → 다른 것 {이름: (그곳, 여기)} ({} = 같음).
    정확: condition.json 전체 (= measure.condition_of) + args.json 의 checkpoint 경로·data_root (실제 경로) + 목록 id (순서까지).
    근사 (있을 때): condition.json 의 model·T·fps·stride·window·preprocess + args.json 의 checkpoint·data_root·목록 id.
    B7 은 checkpoint fingerprint 를 남기지 않으므로 경로까지만; B10 arm 은 fingerprint 까지 (check_arm)."""
    bad = {}
    want = exact_condition(a)
    ids = list_ids(a.list) if a.list else None
    ed = os.path.dirname(a.exact)
    c = load_json(os.path.join(ed, "condition.json"))
    if c is None:
        bad["exact.condition.json"] = ("없음", ed)
    else:
        bad.update({f"exact.{k}": v for k, v in cond_diff(c, want).items()})
    for tag, d in (("exact", ed), ("b7_approx", a.b7_approx_dir if a.b7_approx_dir and os.path.isdir(a.b7_approx_dir) else None)):
        if d is None:
            continue
        ar = load_json(os.path.join(d, "args.json"))
        if ar is None:
            bad[f"{tag}.args.json"] = ("없음", d); continue
        if not same_path(ar.get("model_key"), a.model_key):
            bad[f"{tag}.model_key"] = (ar.get("model_key"), a.model_key)
        if a.data_root and not same_path(ar.get("data_root"), a.data_root):
            bad[f"{tag}.data_root"] = (ar.get("data_root"), a.data_root)
        if ids is not None:
            lp = ar.get("list")
            if not lp or not os.path.exists(lp):
                bad[f"{tag}.list"] = (lp, "없음")
            elif list_ids(lp) != ids:
                bad[f"{tag}.list_ids"] = (lp, a.list)
    if a.b7_approx_dir and os.path.isdir(a.b7_approx_dir):
        c = load_json(os.path.join(a.b7_approx_dir, "condition.json"))
        if c is None:
            bad["b7_approx.condition.json"] = ("없음", a.b7_approx_dir)
        else:
            bad.update({f"b7_approx.{k}": (c.get(k), want.get(k)) for k in ("model", "T", "fps", "stride", "window", "preprocess")
                        if c.get(k) != want.get(k)})
    return bad


def check_arm(a, arm, d, names):
    """B10 arm 의 condition.json 이 지금 조건 (B7 정확과 같은 model·T·fps·stride·window·전처리, 같은 checkpoint 경로·fingerprint,
    data_root, 평가 목록 sha, arm 설정) 과 같은가 → 다른 것 dict. condition.json 이 없으면 None (아직 안 잼)."""
    from utils_local.physical_aware.b10_approx import list_sha, model_fingerprint, parse_arm
    c = load_json(os.path.join(d, "condition.json"))
    if c is None:
        return None
    want = exact_condition(a)
    bad = {k: (c.get(k), want.get(k)) for k in ("model", "T", "fps", "stride", "window", "preprocess") if c.get(k) != want.get(k)}
    if not same_path(c.get("model_key"), a.model_key):
        bad["model_key"] = (c.get("model_key"), a.model_key)
    fp = model_fingerprint(a.model_key)
    if c.get("model_fingerprint") != fp:
        bad["model_fingerprint"] = (c.get("model_fingerprint"), fp)
    if a.data_root and not same_path(c.get("data_root"), a.data_root):
        bad["data_root"] = (c.get("data_root"), a.data_root)
    if c.get("list_sha") != list_sha(names):
        bad["list_sha"] = (c.get("list_sha"), list_sha(names))
    bad.update({k: (c.get(k), v) for k, v in {"arm": arm, **parse_arm(arm)}.items() if c.get(k) != v})
    return bad


COLS = ["method", "kind", "k", "p", "q", "eps_fd", "n_videos", "complete", "pair_direction_n", "mean_possible", "mean_impossible", "direction",
        "n_pairs", "pairs_possible_gt_impossible", "mean_diff", "pair_sign_p", "pair_wilcoxon_p", "scene_possible_gt", "scene_nonzero",
        "scene_sign_p", "auroc_all_videos", "trend_significant", "trend_direction", "pair_direction_agreement", "pair_direction_kappa",
        "pair_diff_spearman", "spearman_possible", "spearman_impossible", "spearman_all", "kendall_possible",
        "spearman_scene_centered_possible", "spearman_scene_centered_impossible", "spearman_scene_centered_all",
        "spearman_scene_std_possible", "spearman_scene_std_all", "a_pass", "b_pass", "c_pass", "verdict", "a_scene_pass",
        "verdict_scene_norm", "time_s_per_video", "peak_vram_mib", "n_timed", "exact_time_s_same_ids", "speedup_vs_exact",
        "grad_s_per_video", "grad_peak_vram_mib", "n_grad"]


def run(a):
    from utils_local.physical_aware.b10_approx import EPS, parse_arm, parse_arms
    if not a.skip_cond_check:
        bad = check_b7(a)
        if bad:
            print(f"[b10 report] B7 의 측정 조건이 지금 조건과 다름 (그곳, 여기): {bad} → 비교하지 않음"); sys.exit(3)
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    names = list_ids(a.list)
    ex = {i: r["score"] for i, r in read_jsonl(a.exact).items() if i in meta and fin(r.get("score"))}
    if len(ex) != len(meta):
        print(f"[b10 report] 경고: 정확 유한 score {len(ex)}/{len(meta)} video → 모든 arm 판단 불가")
    ex_tm = read_timing_hw(a.exact_timing)
    et, ev, en = timing_at([x[:3] for i, x in ex_tm.items() if i in meta and x[0] == a.timing_batch], a.timing_batch)
    rows, methods = [], [("exact", "exact", ex)]
    full = evaluate(meta, ex, ex, a.alpha, a.min_rho, a.min_agree)
    full.update(method="exact", kind="exact", time_s_per_video=et, peak_vram_mib=ev, n_timed=en)
    rows.append(full)
    for arm in parse_arms(a.arms):
        d = os.path.join(a.record_dir, arm)
        p = os.path.join(d, "scores.jsonl")
        if not a.skip_cond_check:   # 점수를 읽기 전에 arm 의 측정 조건을 확인 (다르면 비교하지 않고 멈춤)
            bad = check_arm(a, arm, d, names)
            if bad:
                print(f"[b10 report] {arm}: condition.json 이 지금 조건과 다름 (그곳, 여기): {bad} → 비교하지 않음"); sys.exit(3)
            if bad is None and os.path.exists(p):
                print(f"[b10 report] {arm}: scores.jsonl 은 있는데 condition.json 이 없음 → 비교하지 않음"); sys.exit(3)
        sc = {i: r.get("score") for i, r in read_jsonl(p).items() if i in meta and fin(r.get("score"))} if os.path.exists(p) else {}
        r = evaluate(meta, ex, sc, a.alpha, a.min_rho, a.min_agree)
        r.update(method=arm, kind="arm", **parse_arm(arm), **arm_timing(d, a.timing_batch, ex_tm, meta))
        rows.append(r); methods.append((arm, "arm", sc))
    for k in [int(x) for x in a.b7_ks.split(",") if x.strip()]:
        d = os.path.join(a.b7_approx_dir, f"k={k}")
        p = os.path.join(d, "scores.jsonl")
        if not os.path.exists(p):
            print(f"[b10 report] B7 근사 k={k} 없음 → 줄 없음: {p}"); continue
        sc = {i: r.get("score") for i, r in read_jsonl(p).items() if i in meta and fin(r.get("score"))}
        bc = load_json(os.path.join(a.b7_approx_dir, "condition.json")) or {}   # B7 근사의 실제 설정 (p·q·eps_fd)
        bp, bq, bfd = bc.get("p"), bc.get("q"), bc.get("eps_fd")
        nm = f"b7_k{k}_p{bp}_q{bq}_fd{bfd:g}" if fin(bfd) else f"b7_k{k}"
        r = evaluate(meta, ex, sc, a.alpha, a.min_rho, a.min_agree)
        r.update(method=nm, kind="b7_ref", k=k, p=bp, q=bq, eps_fd=bfd, **arm_timing(d, a.timing_batch, ex_tm, meta))
        rows.append(r); methods.append((nm, "b7_ref", sc))
    oks = [int(x) for x in a.oracle_ks.split(",") if x.strip()]
    orc = oracle_scores(meta, a.exact_sv_dir, oks, eps=EPS) if a.exact_sv_dir and os.path.isdir(a.exact_sv_dir) else {}
    for k in oks:
        sc = orc.get(k, {})
        if len(sc) < 2:
            continue
        r = evaluate(meta, ex, sc, a.alpha, a.min_rho, a.min_agree)
        r.update(method=f"exact_top{k}", kind="topk_baseline", k=k)
        rows.append(r)
    os.makedirs(a.eval_dir, exist_ok=True)
    pre = os.path.join(a.eval_dir, a.name)
    write_csv(pre + "_table.csv", rows)
    write_csv(pre + "_oracle_topk.csv", [r for r in rows if r["kind"] in ("topk_baseline", "exact")])
    vs = [r["verdict"] for r in rows if r["kind"] == "arm"]
    verdict = "예" if "예" in vs else ("판단 불가" if "판단 불가" in vs or not vs else "아니오")
    vn = [r["verdict_scene_norm"] for r in rows if r["kind"] == "arm"]
    vsn = "예" if "예" in vn else ("판단 불가" if "판단 불가" in vn or not vn else "아니오")
    f3 = lambda x: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3g}" if isinstance(x, float) else str(x))
    parts = [f"exact: 짝 {full['pairs_possible_gt_impossible']}/{full['n_pairs']} (p {f3(full['pair_sign_p'])}) 방향 {full['trend_direction']}"]
    for r in rows:
        if r["kind"] in ("arm", "b7_ref") and r["n_videos"] > 1:
            parts.append(f"{r['method']}: rho_P {f3(r.get('spearman_possible'))} (scene 뺌 {f3(r.get('spearman_scene_centered_possible'))}), "
                         f"짝 일치 {f3(r.get('pair_direction_agreement'))}, 짝 {r.get('pairs_possible_gt_impossible')}/{r.get('n_pairs')} "
                         f"(p {f3(r.get('pair_sign_p'))}), 판정 {r['verdict']} / scene 정규화 {r['verdict_scene_norm']}, "
                         f"{f3(r.get('time_s_per_video'))} s/video, {f3((r.get('peak_vram_mib') or float('nan')) / 1024)} GB")
        elif r["kind"] == "arm":
            parts.append(f"{r['method']}: score {r['n_videos']}/{len(meta)} (판단 불가)")
    first_ok = next((r["k"] for r in rows if r["kind"] == "topk_baseline" and r["verdict"] == "예"), None)
    parts.append(f"정확 top-k 기준선 (rSVD 가 완벽할 때의 값) 이 처음 예가 되는 k = {first_ok}")
    crit = {r["method"]: {c: r.get(c) for c in ("spearman_possible", "a_pass", "pair_direction_agreement", "b_pass",
                                                 "trend_significant", "trend_direction", "c_pass", "complete", "verdict",
                                                 "spearman_scene_centered_possible", "a_scene_pass", "verdict_scene_norm",
                                                 "time_s_per_video", "peak_vram_mib", "n_videos")}
            for r in rows if r["kind"] in ("arm", "b7_ref", "topk_baseline")}
    res = {"verdict": verdict, "verdict_scene_norm": vsn, "summary": "; ".join(parts),
           "criterion_rule": (f"arm 마다 예 = (a) 타당 안 Spearman ≥ {a.min_rho} (b) 짝 방향 일치율 (목록의 모든 짝, 부호 −1/0/+1, 분모 = 목록 짝 수) "
                              f"≥ {a.min_agree} (c) 경향 결론 (짝 부호 p<{a.alpha} 여부·평균 짝 diff 방향) 이 정확과 같음; 정확·arm 이 목록의 모든 "
                              f"video·짝에 유한 score 를 갖지 않으면 그 arm 은 판단 불가; verdict = 어떤 arm 이 예면 예, 아니면 판단 불가가 있으면 "
                              f"판단 불가 (b7_ref·topk_baseline 은 판정 밖). scene 정규화 판정 = (a) 대신 scene 평균 뺀 타당 안 Spearman ≥ {a.min_rho}"),
           "exact_trend": [full["trend_significant"], full["trend_direction"]], "topk_baseline_first_pass_k": first_ok,
           "criterion": crit, "rows": rows}
    json.dump(clean(res), open(pre + "_table.json.tmp", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    os.replace(pre + "_table.json.tmp", pre + "_table.json")
    plot_main(meta, ex, methods, rows, pre + ".png")
    plot_pairs([full] + [r for r in rows if r["kind"] in ("arm", "b7_ref") and r["n_videos"] > 1], pre + "_pairdiff.png")
    plot_oracle([r for r in rows if r["kind"] == "topk_baseline"], pre + "_oracle_topk.png", a.min_rho, a.min_agree, a.alpha)
    for centered, sfx in ((False, "_hist"), (True, "_hist_scene_centered")):
        plot_hist(meta, methods, pre + sfx + ".png", centered)
    print(res["summary"])
    return res


def write_csv(path, rows):
    with open(path + ".tmp", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLS, extrasaction="ignore"); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in COLS})
    os.replace(path + ".tmp", path)


def _plt():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def plot_main(meta, ex, methods, rows, path):
    """위: 정확 대 근사 (원값), 아래: scene 평균 뺀 값. 근사 줄 (arm·b7_ref) 마다 한 칸."""
    plt = _plt()
    ms = [m for m in methods if m[1] != "exact" and len(m[2]) > 1]
    if not ms:
        return
    by = {r["method"]: r for r in rows}
    fig, ax = plt.subplots(2, len(ms), figsize=(3.6 * len(ms), 7.0), squeeze=False)
    for j, (name, _, sc) in enumerate(ms):
        ids = [i for i in sc if i in ex]
        rx, ry = scene_residual(ids, meta, ex), scene_residual(ids, meta, sc)
        r = by[name]
        for row, (X, Y, tl) in enumerate(((ex, sc, f"rho_P {r['spearman_possible']:.2f}, agree {r['pair_direction_agreement']:.2f}"),
                                         (rx, ry, f"scene-centered rho_P {r['spearman_scene_centered_possible']:.2f}"))):
            b = ax[row][j]
            for lab, c in (("1", "tab:blue"), ("0", "tab:red")):
                g = [i for i in ids if meta[i]["label"] == lab]
                b.scatter([X[i] for i in g], [Y[i] for i in g], c=c, s=12, label="Possible" if lab == "1" else "Impossible")
            b.set_title(f"{name}\n{tl}", fontsize=8)
            b.set_xlabel("exact VJS" + (" - scene mean" if row else ""), fontsize=8)
            if j == 0:
                b.legend(fontsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_oracle(rows, path, min_rho=0.8, min_agree=0.8, alpha=0.05):
    """정확 top-k 기준선 (rSVD 가 완벽할 때의 값): k 마다 (a) rho_P, (b) 짝 방향 일치, (c) 짝 부호 p (점선 = 판정 문턱)."""
    if not rows:
        return
    plt = _plt()
    ks = [r["k"] for r in rows]
    fig, ax = plt.subplots(1, 3, figsize=(12, 3.4))
    for b, key, thr, lab in ((ax[0], "spearman_possible", min_rho, "(a) Spearman within Possible"),
                             (ax[1], "pair_direction_agreement", min_agree, "(b) pair-direction agreement"),
                             (ax[2], "pair_sign_p", alpha, "(c) pair sign-test p")):
        b.plot(ks, [r[key] for r in rows], "o-"); b.axhline(thr, color="grey", ls=":")
        b.set_xscale("log", base=2); b.set_xlabel("k (top-k of exact sigma)"); b.set_title(lab, fontsize=9)
    fig.suptitle("exact top-k baseline (value if rSVD were perfect; not a bound on rank metrics)", fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_hist(meta, methods, path, centered=False, nb=12):
    """method 마다 타당 (파랑)·위반 (빨강) histogram (같은 bin) + 평균 점선. centered = scene 평균 뺀 값."""
    plt = _plt()
    ms = [m for m in methods if len(m[2]) > 1]
    fig, ax = plt.subplots(1, len(ms), figsize=(3.6 * len(ms), 3.4), squeeze=False)
    for j, (name, _, sc) in enumerate(ms):
        ids = [i for i in sc if i in meta]
        val = scene_residual(ids, meta, sc) if centered else {i: sc[i] for i in ids}
        pos = [val[i] for i in ids if meta[i]["label"] == "1"]; neg = [val[i] for i in ids if meta[i]["label"] == "0"]
        b = ax[0][j]
        if not pos or not neg:
            continue
        lo, hi = min(pos + neg), max(pos + neg)
        edges = [lo + (hi - lo) * t / nb for t in range(nb + 1)] if hi > lo else nb
        b.hist(pos, bins=edges, color="tab:blue", alpha=0.5, label="Possible")
        b.hist(neg, bins=edges, color="tab:red", alpha=0.5, label="Impossible")
        b.axvline(statistics.fmean(pos), color="tab:blue", ls=":"); b.axvline(statistics.fmean(neg), color="tab:red", ls=":")
        b.set_title(f"{name}\nAUROC {auroc(pos, neg):.2f}", fontsize=8)
        if j == 0:
            b.legend(fontsize=7)
    fig.suptitle("B10" + (" (scene mean subtracted)" if centered else ""), fontsize=10)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--list", default=""); ap.add_argument("--exact", required=True)
    ap.add_argument("--exact_sv_dir", default=""); ap.add_argument("--exact_timing", nargs="*", default=[])
    ap.add_argument("--record_dir", default=""); ap.add_argument("--arms", default="")
    ap.add_argument("--b7_approx_dir", default=""); ap.add_argument("--b7_ks", default="3")
    ap.add_argument("--oracle_ks", default=ORACLE_KS)
    ap.add_argument("--timing_batch", type=int, default=2); ap.add_argument("--min_rho", type=float, default=0.8)
    ap.add_argument("--min_agree", type=float, default=0.8); ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--eval_dir", default=""); ap.add_argument("--name", default="B10")
    ap.add_argument("--model_key", default="", help="지금 checkpoint (B7·arm 의 condition·args 와 맞댐)")
    ap.add_argument("--data_root", default="", help="지금 data_root (B7 args.json·arm condition 과 맞댐)")
    ap.add_argument("--skip_cond_check", type=int, default=0, help="1 = 조건 확인 안 함 (CPU 시험 전용)")
    ap.add_argument("--T", type=int, default=8); ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--window", default="center")
    ap.add_argument("--check_only", type=int, default=0, help="1 = B7 조건만 확인 (같으면 exit 0, 다르면 3)")
    a = ap.parse_args(argv)
    if not a.model_key and not a.skip_cond_check:
        ap.error("--model_key 필요 (조건 확인); 시험은 --skip_cond_check 1")
    if a.check_only:
        bad = check_b7(a)
        if bad:
            print(f"[b10 report] B7 의 측정 조건이 지금 조건과 다름 (그곳, 여기): {bad}")
            sys.exit(3)
        print("[b10 report] B7 조건 = 지금 조건"); return
    if not a.eval_dir:
        ap.error("--eval_dir 필요")
    run(a)


if __name__ == "__main__":
    main()
