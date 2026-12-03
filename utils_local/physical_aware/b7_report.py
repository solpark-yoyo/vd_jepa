"""B7 (CPU): 근사 VJS (b6_approx, rSVD top-k) 가 정확 VJS (jepa_score.measure) 의 두 기능을 지키는지 — 같은 40 video (10 scene complete quartet).
  1) 경향·구분: 타당 (Possible) 대 위반 (Impossible) 평균·방향, 짝 부호 검정, complete quartet scene 부호 검정, AUROC; 정확과 방향 일치 여부
     + 짝 diff 의 Wilcoxon, 타당>위반 짝 비율, 짝 방향의 근사·정확 일치율과 Cohen κ
  2) 그룹 안 순서: 타당만·위반만·전체 40 에서 근사 대 정확 Spearman·Kendall tau-b, top-5 / bottom-5 겹침, scene 평균을 뺀 잔차 Spearman

  seed:    python -m utils_local.physical_aware.b7_report seed --list L.csv --src_dirs <B1_scores/Main_T=8_fps=4 …> --out <exact_dir> \
               --model <V-JEPA 2 폴더 이름> --T 8 --fps 4 [--window center]
           이미 잰 정확 score 를 실행할 조건 전체 (--model·--T·--fps·--window + 나머지는 measure 기본 = measure.condition_of 가 만드는
           condition.json 전체: stride·transform·transform_seed·eps·preprocess 까지) 와 condition.json 이 같은 원본에서만 복사:
           scores.jsonl 줄 (+ "copied_from"), timing.csv 줄 (device·gpu 포함), sv/·emb/ npy. 원본 폴더는 읽기만. out 에 유한 score 가 이미 있는 id 는 건너뜀
           (score null 은 끝난 것이 아님 → 원본에 유한 값이 있으면 복사). 시작할 때 newline 없이 끝난 마지막 줄을 고침:
           온전한 줄 (jsonl = id 있는 JSON, csv = header 와 같은 열 수) 이면 newline 만 붙이고, 잘린 줄이면 <파일>.partial_<시각> 으로 떼어 냄;
           out 에 이미 있는 id 는 그 뒤에 셈.
           그 뒤 measure 가 같은 out 에서 남은 video 만 잼.
  analyze: python -m utils_local.physical_aware.b7_report analyze --list L.csv --exact <exact_dir>/scores.jsonl --approx_dir <approx_dir> \
               --ks 3,8,16 --exact_timing <exact_dir>/timing.csv --out_prefix <dir>/B7
           → <prefix>_trend.csv, <prefix>_order.csv, <prefix>_table.json, <prefix>.png (그룹 상자·산점도), <prefix>_pairdiff.png,
             eval/<name>_hist.png·_hist_scene_centered.png (+ _bins.csv): 타당·위반 histogram (같은 bin, 평균 점선). GPU 없이 다시 실행하면 다시 그림.
           완전성: 목록의 (scene, pair) 마다 타당 (label 1)·위반 (label 0) 이 정확히 하나씩이어야 하고, 정확·모든 k 가 목록 전체 video 에
           유한 score 를 가지고 모든 짝이 갖춰져야 판정 (아니면 그 k·전체 판단 불가).
           짝 방향 일치율 = 목록의 모든 짝에서 sign(정확 diff) == sign(근사 diff) (−1/0/+1; 동률도 그대로 셈). 시간 = 모든 방법에 timing 이 있는
           공통 id (같은 batch, 같은 하드웨어 device·gpu; 그런 id 가 가장 많은 하드웨어 하나) 만으로.
"""
import argparse
import csv
import glob
import json
import math
import os
import shutil
import statistics
import time

from utils_local.physical_aware.b2_compare import auroc, clean
from utils_local.physical_aware.b6_report import direction, group_stats, read_jsonl, spearman, sv_name, timing_at


def kendall_tau_b(a, b):
    """Kendall tau-b (동률 보정). n<2 거나 한쪽이 모두 같으면 nan."""
    n = len(a)
    conc = disc = ta = tb = 0
    for i in range(n):
        for j in range(i + 1, n):
            da, db = a[i] - a[j], b[i] - b[j]
            if da == 0 and db == 0:
                continue
            if da == 0:
                ta += 1
            elif db == 0:
                tb += 1
            elif (da > 0) == (db > 0):
                conc += 1
            else:
                disc += 1
    den = math.sqrt((conc + disc + ta) * (conc + disc + tb))
    return (conc - disc) / den if den else float("nan")


def topk_overlap(ids, x, y, m=5, top=True):
    """ids 중 x 기준 위 (또는 아래) m 개와 y 기준 위 (아래) m 개의 겹침 수."""
    m = min(m, len(ids))
    sx = sorted(ids, key=lambda i: x[i], reverse=top)[:m]
    sy = sorted(ids, key=lambda i: y[i], reverse=top)[:m]
    return len(set(sx) & set(sy))


def cohen_kappa(x, y):
    """두 범주 목록 (bool 또는 −1/0/+1) 의 Cohen κ. 기대 일치가 1 이면 (모두 한 값) 관측 일치도 1 일 때 1, 아니면 nan."""
    n = len(x)
    if n == 0:
        return float("nan")
    po = sum(a == b for a, b in zip(x, y)) / n
    cats = set(x) | set(y)
    pe = sum((sum(a == c for a in x) / n) * (sum(b == c for b in y) / n) for c in cats)
    if pe == 1:
        return 1.0 if po == 1 else float("nan")
    return (po - pe) / (1 - pe)


def scene_residual(ids, meta, s):
    """scene 마다 평균을 뺀 값 {id: s - mean_scene(s)} (ids 안에서)."""
    by = {}
    for i in ids:
        by.setdefault(meta[i]["scene"], []).append(s[i])
    mu = {k: statistics.fmean(v) for k, v in by.items()}
    return {i: s[i] - mu[meta[i]["scene"]] for i in ids}


def sgn(x):
    return (x > 0) - (x < 0)


def fin(x):
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def pair_groups(meta):
    """목록의 (scene, pair) → label 목록. → (모든 (scene, pair) 정렬, label 이 1·0 정확히 하나씩이 아닌 (scene, pair) → label 목록)."""
    g = {}
    for m in meta.values():
        g.setdefault((m["scene"], m.get("pair", "")), []).append(m["label"])
    bad = {k: sorted(v) for k, v in g.items() if sorted(v) != ["0", "1"]}
    return sorted(g), bad


def expected_pairs(meta):
    """목록의 모든 (scene, pair) (label 이 1·0 하나씩이 아닌 것도 포함 → 그 짝은 pair_diffs 에 없어 빠진 짝으로 셈)."""
    return pair_groups(meta)[0]


def _whole_line(path, tail):
    """newline 없이 끝난 마지막 줄이 온전한가: jsonl = id 있는 JSON 객체, csv = 첫 줄 (header) 과 같은 열 수."""
    try:
        txt = tail.decode()
    except UnicodeDecodeError:
        return False
    if path.endswith(".jsonl"):
        try:
            r = json.loads(txt)
        except json.JSONDecodeError:
            return False
        return isinstance(r, dict) and "id" in r
    if path.endswith(".csv"):
        with open(path, newline="") as f:
            head = next(csv.reader(f), None)
        row = next(csv.reader([txt]), None)
        return head is not None and row is not None and len(row) == len(head) and row != head
    return False


def repair_tail(path):
    """newline 없이 끝난 마지막 줄: 온전하면 newline 만 붙이고, 잘렸으면 <path>.partial_<시각> 으로 떼어 내고 파일을 마지막 newline 까지로."""
    if not os.path.exists(path) or os.path.getsize(path) == 0:
        return False
    with open(path, "rb+") as f:
        data = f.read()
        if data.endswith(b"\n"):
            return False
        cut = data.rfind(b"\n") + 1
        if _whole_line(path, data[cut:]):
            f.seek(0, os.SEEK_END); f.write(b"\n")
            print(f"[b7 seed] 마지막 줄에 newline 만 붙임: {path}")
            return True
        with open(f"{path}.partial_{time.strftime('%Y%m%dT%H%M%S')}", "wb") as g:
            g.write(data[cut:])
        f.seek(cut); f.truncate()
    print(f"[b7 seed] 잘린 마지막 줄을 떼어 냄: {path}")
    return True


def pair_diffs(meta, s):
    """{(scene, pair): s(Possible) - s(Impossible)} (두 video 모두 있는 짝만)."""
    g = {}
    for i, m in meta.items():
        if i in s:
            g.setdefault((m["scene"], m.get("pair", "")), {})[m["label"]] = s[i]
    return {k: v["1"] - v["0"] for k, v in g.items() if "1" in v and "0" in v}


def trend_call(r, alpha=0.05):
    """경향 결론: (유의 여부 = 짝 부호 검정 p < alpha, 방향 = 평균 짝 diff 부호 'Possible'/'Impossible')."""
    d, p = r.get("mean_diff"), r.get("pair_sign_p")
    sig = p is not None and not math.isnan(p) and p < alpha
    dirn = "Possible" if d is not None and d > 0 else "Impossible" if d is not None and d < 0 else "none"
    return sig, dirn


COND = ("model", "T", "fps", "stride", "window", "transform", "transform_seed", "eps", "preprocess")
INTENDED = ("model", "T", "fps", "window")            # seed 가 받는 실행 조건 (나머지 COND 는 원본·out 끼리 같아야 함)


def intended_condition(a):
    """뒤이어 measure 가 이 out 에서 돌 조건 전체 (measure.condition_of; --model·--T·--fps·--window 외는 measure 기본).
    --model·--T·--fps 중 하나라도 없으면 None (그때는 받은 값만 비교)."""
    if a.model is None or a.T is None or a.fps is None:
        return None
    from utils_local.jepa_score import measure as M
    argv = ["--data_root", ".", "--model_key", a.model, "--out", ".", "--T", str(a.T), "--fps", str(a.fps)]
    if a.window is not None:
        argv += ["--window", a.window]
    return M.condition_of(M.parse(argv))


def cond_diff(x, y):
    return {k: (x.get(k), y.get(k)) for k in sorted(set(x) | set(y)) if x.get(k) != y.get(k)}


def cmd_seed(a):
    want = [r["video"] for r in csv.DictReader(open(a.list))]
    os.makedirs(a.out, exist_ok=True)
    out_sc = os.path.join(a.out, "scores.jsonl"); out_tm = os.path.join(a.out, "timing.csv")
    repair_tail(out_sc); repair_tail(out_tm)                   # 고친 뒤에 have 를 셈 (온전한 마지막 줄도 셈)
    have = {i for i, r in read_jsonl(out_sc).items() if fin(r.get("score"))} if os.path.exists(out_sc) else set()
    full = intended_condition(a)
    intended = {"model": a.model, "T": a.T, "fps": None if a.fps is None else float(a.fps), "window": a.window}
    intended = full if full is not None else {k: v for k, v in intended.items() if v is not None}
    cond_path = os.path.join(a.out, "condition.json")
    cond = json.load(open(cond_path)) if os.path.exists(cond_path) else None
    if cond is not None and (cond_diff(cond, intended) if full is not None else any(cond.get(k) != v for k, v in intended.items())):
        raise SystemExit(f"[b7 seed] {a.out} 의 condition.json 이 실행 조건과 다름: "
                         f"{cond_diff(cond, intended) if full is not None else { k: (cond.get(k), v) for k, v in intended.items() if cond.get(k) != v} }"
                         f" → 다른 --out 을 쓰세요")
    n_copy = 0
    for src in a.src_dirs:
        cp = os.path.join(src, "condition.json")
        if not os.path.exists(cp):
            print(f"[b7 seed] 건너뜀 (condition.json 없음): {src}"); continue
        sc = json.load(open(cp))
        if full is not None and cond_diff(sc, full):
            print(f"[b7 seed] 건너뜀 (실행 조건 전체와 다름 {cond_diff(sc, full)}): {src}"); continue
        if any(sc.get(k) != v for k, v in intended.items()):
            print(f"[b7 seed] 건너뜀 (실행 조건과 다름 { {k: (sc.get(k), v) for k, v in intended.items() if sc.get(k) != v} }): {src}"); continue
        if cond is None:
            cond = sc
            with open(cond_path + ".tmp", "w") as f:
                json.dump(sc, f, indent=1)
            os.replace(cond_path + ".tmp", cond_path)
        if any(sc.get(k) != cond.get(k) for k in COND):
            print(f"[b7 seed] 건너뜀 (측정 조건이 다름): {src}"); continue
        rows = {}
        for p in sorted(glob.glob(os.path.join(src, "scores*.jsonl"))):
            rows.update(read_jsonl(p))
        tm = {}
        for p in sorted(glob.glob(os.path.join(src, "timing*.csv"))):
            for r in csv.DictReader(open(p)):
                tm[r["id"]] = r
        take = [v for v in want if v in rows and v not in have and fin(rows[v].get("score"))]
        if not take:
            continue
        new_tm = not os.path.exists(out_tm) or os.path.getsize(out_tm) == 0
        with open(out_sc, "a") as fs, open(out_tm, "a", newline="") as ft:
            w = None
            for v in take:
                for sub in ("sv", "emb"):
                    s = os.path.join(src, sub, sv_name(v))
                    if os.path.exists(s):
                        os.makedirs(os.path.join(a.out, sub), exist_ok=True)
                        shutil.copyfile(s, os.path.join(a.out, sub, sv_name(v)))
                if v in tm:
                    if w is None:
                        w = csv.DictWriter(ft, fieldnames=list(tm[v].keys()))
                        if new_tm:
                            w.writeheader(); new_tm = False
                    w.writerow(tm[v])
                fs.write(json.dumps({**rows[v], "copied_from": os.path.abspath(src)}) + "\n")
                have.add(v); n_copy += 1
    print(f"[b7 seed] 복사 {n_copy} video, 이제 {len([v for v in want if v in have])}/{len(want)} 있음 -> {a.out}")


def read_timing_ids(paths):
    """timing.csv 들 → {id: (batch_size, total_s, peak_vram_mib)} (같은 id 는 마지막 줄). 하드웨어를 보려면 read_timing_hw."""
    return {i: x[:3] for i, x in read_timing_hw(paths).items()}


def common_timing(tms, ids, bs):
    """방법마다 {id: (bs, t, v)} → batch bs 이고 모든 방법에 있는 목록 id 만의 [(bs, t, v)] 목록들, 공통 id 수 (하드웨어 안 봄; B7 은 common_timing_hw)."""
    com = set(ids)
    for tm in tms:
        com &= {i for i, x in tm.items() if x[0] == bs}
    return [[tm[i] for i in sorted(com)] for tm in tms], len(com)


def read_timing_hw(paths):
    """timing.csv 들 → {id: (batch_size, total_s, peak_vram_mib, hw)} (hw = "device|gpu"; 같은 id 는 마지막 줄)."""
    out = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        for r in csv.DictReader(open(p)):
            try:
                out[r["id"]] = (int(r.get("batch_size") or 1), float(r["total_s"]), float(r["peak_vram_mib"]),
                                f"{r.get('device') or ''}|{r.get('gpu') or ''}")
            except (KeyError, TypeError, ValueError):
                continue
    return out


def common_timing_hw(tms, ids, bs):
    """방법마다 {id: (bs, t, v, hw)} → batch bs 이고 모든 방법에서 같은 하드웨어 hw 로 잰 목록 id 만의 [(bs, t, v)] 목록들,
    공통 id 수, hw. 하드웨어가 여럿이면 그런 id 가 가장 많은 것 하나 (같으면 이름순 첫째) 만 씀 (다른 하드웨어 시간을 섞지 않음)."""
    by = {}
    for i in ids:
        xs = [tm.get(i) for tm in tms]
        if all(x is not None and x[0] == bs for x in xs) and len({x[3] for x in xs}) == 1:
            by.setdefault(xs[0][3], []).append(i)
    if not by:
        return [[] for _ in tms], 0, None
    hw = sorted(by, key=lambda h: (-len(by[h]), h))[0]
    com = sorted(by[hw])
    return [[tm[i][:3] for i in com] for tm in tms], len(com), hw


def completeness(meta, sc, exp_pairs):
    """목록 전체 video 의 유한 score 와 목록의 모든 짝이 있는가. (scene, pair) 마다 label 1·0 이 정확히 하나씩이어야 함."""
    miss_v = [i for i in meta if i not in sc]
    pd = pair_diffs(meta, sc)
    _, bad = pair_groups(meta)
    miss_p = [q for q in exp_pairs if q not in pd or q in bad]
    return {"n_list": len(meta), "n_scored": len(meta) - len(miss_v), "n_missing_videos": len(miss_v), "missing_videos": miss_v[:10],
            "n_pairs_expected": len(exp_pairs), "n_missing_pairs": len(miss_p), "n_malformed_pairs": len(bad),
            "malformed_pairs": [f"{k[0]}#{k[1]}: {v}" for k, v in sorted(bad.items())][:10],
            "complete": not miss_v and not miss_p and not bad}


def cmd_analyze(a):
    ks = [int(x) for x in a.ks.split(",")]
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    exp_pairs = expected_pairs(meta)
    ex = {i: r["score"] for i, r in read_jsonl(a.exact).items() if i in meta and fin(r.get("score"))}
    methods = [("full", None, ex)]
    for k in ks:
        p = os.path.join(a.approx_dir, f"k={k}", "scores.jsonl")
        sc = {i: r["score"] for i, r in read_jsonl(p).items() if i in meta and fin(r.get("score"))} if os.path.exists(p) else {}
        methods.append((f"approx_k{k}", k, sc))
    tms = [read_timing_hw(a.exact_timing) if k is None else read_timing_hw([os.path.join(a.approx_dir, f"k={k}", "timing.csv")])
           for _, k, _ in methods]
    tsel, n_tcom, hw = common_timing_hw(tms, meta, a.timing_batch)
    tsel1, n_tcom1, hw1 = common_timing_hw(tms, meta, 1)
    ex_pd = pair_diffs(meta, ex)
    trend, order = [], []
    full_dir = None
    for j, (name, k, sc) in enumerate(methods):
        g = group_stats(meta, sc)
        pos = [s for i, s in sc.items() if meta[i]["label"] == "1"]; neg = [s for i, s in sc.items() if meta[i]["label"] == "0"]
        t, v, n = timing_at(tsel[j], a.timing_batch); t1, v1, n1 = timing_at(tsel1[j], 1)
        r = {"method": name, "k": k, "n_possible": len(pos), "n_impossible": len(neg),
             "mean_possible": statistics.fmean(pos) if pos else float("nan"),
             "mean_impossible": statistics.fmean(neg) if neg else float("nan"),
             "sd_possible": statistics.stdev(pos) if len(pos) > 1 else float("nan"),
             "sd_impossible": statistics.stdev(neg) if len(neg) > 1 else float("nan"), **g}
        r["direction"] = direction(r)
        r["frac_pairs_possible_gt"] = r["pairs_possible_gt_impossible"] / r["n_pairs"] if r["n_pairs"] else float("nan")
        sig, dirn = trend_call(r, a.alpha)
        r["trend_significant"] = sig; r["trend_direction"] = dirn
        pd = pair_diffs(meta, sc)
        r["completeness"] = completeness(meta, sc, exp_pairs)
        com = [q for q in exp_pairs if q in ex_pd and q in pd]       # 목록의 모든 짝 (동률 포함), 부호 −1/0/+1
        xa = [sgn(ex_pd[q]) for q in com]; ya = [sgn(pd[q]) for q in com]
        r["pair_direction_n"] = len(com)
        r["pair_direction_agreement"] = sum(u == v for u, v in zip(xa, ya)) / len(com) if com else float("nan")
        r["pair_direction_kappa"] = cohen_kappa(xa, ya)
        r["pair_diffs"] = {f"{q[0]}#{q[1]}": d for q, d in sorted(pd.items())}
        if k is None:
            full_dir = r["direction"]
        r["direction_agrees_with_full"] = r["direction"] == full_dir if full_dir in ("Possible", "Impossible") else None
        r.update({"timing_batch": a.timing_batch, "time_s_per_video": t, "peak_vram_mib": v, "n_timed": n,
                  "time_s_per_video_bs1": t1, "peak_vram_mib_bs1": v1, "n_timed_bs1": n1, "timing_common_ids": n_tcom,
                  "timing_hw": hw, "timing_hw_bs1": hw1})
        trend.append(r)
        if k is None:
            continue
        for grp, lab in (("Possible", "1"), ("Impossible", "0"), ("all", None)):
            ids = [i for i in meta if i in sc and i in ex and (lab is None or meta[i]["label"] == lab)]
            x = [ex[i] for i in ids]; y = [sc[i] for i in ids]
            rx, ry = scene_residual(ids, meta, ex), scene_residual(ids, meta, sc)
            order.append({"k": k, "group": grp, "n": len(ids), "spearman": spearman(x, y), "kendall_tau_b": kendall_tau_b(x, y),
                          "spearman_scene_resid": spearman([rx[i] for i in ids], [ry[i] for i in ids]),
                          "top5_overlap": topk_overlap(ids, ex, sc, 5, True), "bottom5_overlap": topk_overlap(ids, ex, sc, 5, False)})
    ft = trend[0]["time_s_per_video"]; fv = trend[0]["peak_vram_mib"]
    ft1 = trend[0]["time_s_per_video_bs1"]; fv1 = trend[0]["peak_vram_mib_bs1"]
    div = lambda x, y: x / y if y and not math.isnan(x) and not math.isnan(y) else float("nan")
    for r in trend:
        r["speedup_vs_full"] = div(ft, r["time_s_per_video"]); r["vram_ratio_vs_full"] = div(r["peak_vram_mib"], fv)
        r["speedup_vs_full_bs1"] = div(ft1, r["time_s_per_video_bs1"]); r["vram_ratio_vs_full_bs1"] = div(r["peak_vram_mib_bs1"], fv1)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    for rows, sfx in ((trend, "_trend.csv"), (order, "_order.csv")):
        if not rows:
            continue
        cols = [c for c in rows[0].keys() if c not in ("pair_diffs", "completeness")]
        with open(a.out_prefix + sfx, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
            for r in rows:
                w.writerow({c: r.get(c) for c in cols})
    # 미리 정한 기준 (shell 머리말과 같음): k 마다 "근사가 정확의 기능을 낸다" = (a) 타당 20 안 Spearman ≥ min_rho (0.8)
    #   (b) 짝 방향 일치율 ≥ min_agree (0.8) (c) 경향 결론 (짝 부호 검정 p<alpha 여부 + 평균 짝 diff 방향) 이 정확과 같음
    ok, crit, unk = [], {}, []
    fsig, fdir = trend[0]["trend_significant"], trend[0]["trend_direction"]
    full_ok = trend[0]["completeness"]["complete"]
    for k in ks:
        tr = [r for r in trend if r["k"] == k][0]
        sp = {o["group"]: o for o in order if o["k"] == k}
        rp = sp["Possible"]["spearman"]
        ca = rp is not None and not math.isnan(rp) and rp >= a.min_rho
        ag = tr["pair_direction_agreement"]
        cb = ag is not None and not math.isnan(ag) and ag >= a.min_agree
        cc = tr["trend_significant"] == fsig and tr["trend_direction"] == fdir
        complete = full_ok and tr["completeness"]["complete"]
        vk = ("예" if ca and cb and cc else "아니오") if complete else "판단 불가"
        crit[f"k{k}"] = {"a_spearman_possible": rp, "a_pass": ca, "b_pair_agreement": ag, "b_pass": cb,
                         "c_trend": [tr["trend_significant"], tr["trend_direction"]], "c_full_trend": [fsig, fdir], "c_pass": cc,
                         "complete": complete, "verdict": vk}
        if not complete:
            crit[f"k{k}"]["incomplete"] = {"full": trend[0]["completeness"], f"k{k}": tr["completeness"]}
        ok.append(vk == "예"); unk.append(vk == "판단 불가")
    f3 = lambda x: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else (f"{x:.3g}" if isinstance(x, float) else str(x))
    parts = []
    for r in trend:
        s = (f"{r['method']}: 높은 쪽 {r['direction']} (평균 P {f3(r['mean_possible'])} / I {f3(r['mean_impossible'])}), 짝 "
             f"{r['pairs_possible_gt_impossible']}/{r['n_pairs']} (p {f3(r['pair_sign_p'])}), scene {r['scene_possible_gt']}/{r['scene_nonzero']} "
             f"(p {f3(r['scene_sign_p'])}), AUROC {f3(r['auroc_all_videos'])}")
        if r["k"] is not None:
            sp = {o["group"]: o for o in order if o["k"] == r["k"]}
            s += (f", 짝 방향 일치 {f3(r['pair_direction_agreement'])} (κ {f3(r['pair_direction_kappa'])}), rho P {f3(sp['Possible']['spearman'])} "
                  f"I {f3(sp['Impossible']['spearman'])} 전체 {f3(sp['all']['spearman'])}, 판정 {crit['k' + str(r['k'])]['verdict']}")
        s += f", {f3(r['time_s_per_video'])} s/video"
        parts.append(s)
    res = {"verdict": "예" if any(ok) else ("판단 불가" if any(unk) else "아니오"), "summary": "; ".join(parts),
           "criterion_rule": (f"k 마다 예 = (a) 타당 안 Spearman ≥ {a.min_rho} 이고 (b) 짝 방향 일치율 (목록의 모든 짝, 부호 −1/0/+1) ≥ {a.min_agree} 이고 "
                              f"(c) 경향 결론 (짝 부호 검정 p<{a.alpha} 여부·평균 짝 diff 방향) 이 정확과 같음; 정확·그 k 가 목록 전체 video·짝을 "
                              f"유한 score 로 갖지 않으면 그 k 는 판단 불가; 전체 verdict = 어떤 k 가 예면 예, 아니면 판단 불가가 있으면 판단 불가"),
           "criterion": crit, "trend": trend, "order": order}
    json.dump(clean(res), open(a.out_prefix + "_table.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(meta, methods, trend, order, ks, a.out_prefix + ".png")
    plot_pairs(trend, a.out_prefix + "_pairdiff.png")
    ev = os.path.join(os.path.dirname(os.path.abspath(a.out_prefix)), "eval")
    base = os.path.basename(a.out_prefix)
    n1 = sum(m["label"] == "1" for m in meta.values()); n0 = sum(m["label"] == "0" for m in meta.values())
    title = a.hist_title or (f"B7: 근사 VJS 타당성 (그룹별 {n1})" if n1 == n0 else f"B7: 근사 VJS 타당성 (타당 {n1} · 위반 {n0})")
    for centered, sfx in ((False, "_hist"), (True, "_hist_scene_centered")):
        plot_hist(meta, methods, trend, os.path.join(ev, base + sfx), centered=centered, title=title)
    print(res["summary"])
    return res


def plot(meta, methods, trend, order, ks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    n = len(methods)
    fig, ax = plt.subplots(2, n, figsize=(4.0 * n, 7.6), squeeze=False)
    ex = methods[0][2]
    for j, (name, k, sc) in enumerate(methods):
        pos = [s for i, s in sc.items() if meta[i]["label"] == "1"]; neg = [s for i, s in sc.items() if meta[i]["label"] == "0"]
        b = ax[0][j]
        if pos and neg:
            b.boxplot([pos, neg], labels=["Possible", "Impossible"], widths=0.5)
            for x0, vals, c in ((1, pos, "tab:blue"), (2, neg, "tab:red")):
                b.scatter([x0 + (h % 7 - 3) * 0.03 for h in range(len(vals))], vals, s=10, c=c, alpha=0.7)
        tr = trend[j]
        b.set_title(f"{'full VJS' if k is None else f'approx S_{k}'}: higher = {tr['direction']}\n"
                    f"pairs {tr['pairs_possible_gt_impossible']}/{tr['n_pairs']} P>I, AUROC {tr['auroc_all_videos']:.2f}", fontsize=9)
        s = ax[1][j]
        if k is None:
            s.axis("off")
            s.text(0.02, 0.5, "\n".join(f"{r['method']}: {r['time_s_per_video']:.2f} s/video, {r['peak_vram_mib'] / 1024:.1f} GB"
                                        for r in trend), fontsize=9, va="center")
            continue
        for lab, c, nm in (("1", "tab:blue", "Possible"), ("0", "tab:red", "Impossible")):
            ids = [i for i in sc if i in ex and meta[i]["label"] == lab]
            s.scatter([ex[i] for i in ids], [sc[i] for i in ids], c=c, s=16, label=nm)
        sp = {o["group"]: o["spearman"] for o in order if o["k"] == k}
        s.set_title(f"k={k}: Spearman P {sp.get('Possible', float('nan')):.2f}, I {sp.get('Impossible', float('nan')):.2f}, "
                    f"all {sp.get('all', float('nan')):.2f}", fontsize=9)
        s.set_xlabel("full VJS (sum of 1024 log sigma)"); s.set_ylabel(f"approx S_{k}")
        if j == 1:
            s.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def plot_pairs(trend, path):
    """짝 diff (Possible − Impossible) 막대: 정확 대 근사 k. 척도가 달라 method 마다 diff 를 그 method 의 sd 로 나눔 (부호·상대 크기 비교용)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    keys = sorted(trend[0]["pair_diffs"], key=lambda q: trend[0]["pair_diffs"][q])
    fig, ax = plt.subplots(figsize=(max(8, 0.55 * len(keys)), 4.2))
    w = 0.8 / len(trend)
    cols = ["black", "tab:green", "tab:orange", "tab:purple", "tab:brown"]
    for j, r in enumerate(trend):
        d = r["pair_diffs"]; vals = [d.get(q, float("nan")) for q in keys]
        fin = [v for v in vals if not math.isnan(v)]
        sd = statistics.pstdev(fin) if len(fin) > 1 else 1.0
        ax.bar([i + (j - (len(trend) - 1) / 2) * w for i in range(len(keys))], [v / (sd or 1.0) for v in vals], width=w,
               color=cols[j % len(cols)], label=f"{r['method']} ({r['pairs_possible_gt_impossible']}/{r['n_pairs']} P>I)")
    ax.axhline(0, color="grey", lw=1)
    ax.set_xticks(range(len(keys))); ax.set_xticklabels([q.split("/")[0][:10] + "/" + q.split("#")[1] for q in keys], rotation=70, fontsize=7)
    ax.set_ylabel("pair diff (Possible - Impossible) / sd"); ax.legend(fontsize=8)
    ax.set_title("pair differences, sorted by full VJS (bars above 0: Possible higher)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def hist_bins(vals, nb=12):
    """같은 bin 경계 (두 그룹 합친 범위를 nb 등분)."""
    lo, hi = min(vals), max(vals)
    if hi == lo:
        lo, hi = lo - 0.5, hi + 0.5
    return [lo + (hi - lo) * i / nb for i in range(nb + 1)]


def hist_counts(vals, edges):
    """edges 로 센 개수 (마지막 bin 은 오른쪽 끝 포함)."""
    c = [0] * (len(edges) - 1)
    for v in vals:
        j = min(max(int((v - edges[0]) / (edges[-1] - edges[0]) * (len(edges) - 1)), 0), len(edges) - 2)
        c[j] += 1
    return c


def plot_hist(meta, methods, trend, prefix, centered=False, title="", nb=12):
    """정확·근사 k 마다 패널 하나: 타당 (파랑)·위반 (빨강) 을 같은 bin 으로 겹친 histogram + 그룹 평균 점선.
    centered=True: video 마다 scene (quartet) 평균을 뺀 값. 패널 제목 = AUROC (그 값으로) · 짝 부호 검정 p (짝 diff 는 centering 과 무관).
    → <prefix>.png, <prefix>_bins.csv (GPU 없이 scores 만으로 다시 그림)."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for fam in ("Noto Sans CJK KR", "Noto Sans CJK JP", "NanumGothic"):
        if any(f.name == fam for f in font_manager.fontManager.ttflist):
            plt.rcParams["font.family"] = fam; break
    plt.rcParams["axes.unicode_minus"] = False
    os.makedirs(os.path.dirname(prefix), exist_ok=True)
    fig, ax = plt.subplots(1, len(methods), figsize=(4.2 * len(methods), 3.8), squeeze=False)
    rows = []
    for j, (name, k, sc) in enumerate(methods):
        ids = [i for i in sc if i in meta]
        val = scene_residual(ids, meta, sc) if centered else {i: sc[i] for i in ids}
        pos = [val[i] for i in ids if meta[i]["label"] == "1"]; neg = [val[i] for i in ids if meta[i]["label"] == "0"]
        b = ax[0][j]
        if not pos or not neg:
            b.set_title(f"{name}: no data"); continue
        edges = hist_bins(pos + neg, nb)
        b.hist(pos, bins=edges, color="tab:blue", alpha=0.5, label=f"Possible ({len(pos)})")
        b.hist(neg, bins=edges, color="tab:red", alpha=0.5, label=f"Impossible ({len(neg)})")
        mp, mn = statistics.fmean(pos), statistics.fmean(neg)
        b.axvline(mp, color="tab:blue", ls=":", lw=2); b.axvline(mn, color="tab:red", ls=":", lw=2)
        au = auroc(pos, neg); pp = trend[j].get("pair_sign_p")
        lab = "Full VJS" if k is None else f"approx VJS k={k}"
        b.set_title(f"{lab}\nAUROC {au:.2f} · pair sign p {pp:.2g}", fontsize=10)
        b.set_xlabel(("VJS − scene mean" if centered else "VJS") + (" (sum of 1024 log σ)" if k is None else f" (S_{k})"))
        b.set_ylabel("count")
        if j == 0:
            b.legend(fontsize=8)
        cp, cn = hist_counts(pos, edges), hist_counts(neg, edges)
        for t in range(nb):
            rows.append({"method": name, "k": k, "centered": int(centered), "bin_lo": edges[t], "bin_hi": edges[t + 1],
                         "count_possible": cp[t], "count_impossible": cn[t]})
        rows.append({"method": name, "k": k, "centered": int(centered), "bin_lo": "mean", "bin_hi": "",
                     "count_possible": mp, "count_impossible": mn, "auroc": au, "pair_sign_p": pp})
    fig.suptitle(title + (" — scene 평균을 뺀 VJS" if centered else ""), fontsize=12)
    fig.tight_layout(); fig.savefig(prefix + ".png", dpi=110); plt.close(fig)
    with open(prefix + "_bins.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["method", "k", "centered", "bin_lo", "bin_hi", "count_possible", "count_impossible", "auroc", "pair_sign_p"])
        w.writeheader(); w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("seed")
    s.add_argument("--list", required=True); s.add_argument("--src_dirs", nargs="*", default=[]); s.add_argument("--out", required=True)
    s.add_argument("--model", default=None, help="실행 조건: V-JEPA 2 폴더 이름 (measure 의 condition.json model)")
    s.add_argument("--T", type=int, default=None); s.add_argument("--fps", type=float, default=None); s.add_argument("--window", default=None)
    n = sub.add_parser("analyze")
    n.add_argument("--list", required=True); n.add_argument("--exact", required=True); n.add_argument("--approx_dir", required=True)
    n.add_argument("--ks", default="3,8,16"); n.add_argument("--exact_timing", nargs="*", default=[])
    n.add_argument("--timing_batch", type=int, default=2); n.add_argument("--min_rho", type=float, default=0.8)
    n.add_argument("--min_agree", type=float, default=0.8); n.add_argument("--alpha", type=float, default=0.05)
    n.add_argument("--out_prefix", required=True)
    n.add_argument("--hist_title", default="", help="없으면 목록의 실제 그룹 크기로 'B7: 근사 VJS 타당성 (그룹별 n)'")
    a = ap.parse_args(argv)
    cmd_seed(a) if a.cmd == "seed" else cmd_analyze(a)


if __name__ == "__main__":
    main()
