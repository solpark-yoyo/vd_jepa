"""B6 (CPU): 근사 JEPA-SCORE (b6_approx) 대 정확 JEPA-SCORE (B1) — 목록·정확 score 합치기, 표·그림.

  merge: B1 목록·score (online 8 + 선택 n10 …) 를 하나로 → B6_list_<SPLIT>.csv, B6_exact.jsonl
         python -m utils_local.physical_aware.b6_report merge --lists L1 [L2 …] --exact S1 [S2 …] --sv_dirs D1 [D2 …] \
             --ks 3,8,16 --out_list B6_list.csv --out_exact B6_exact.jsonl [--model M --T 8 --fps 4 --window center]
         B6_exact.jsonl 한 줄 = {"id", "score" (전체 Σ log σ), "exact_top": {k: Σ_{i≤k} log σ_i}, "sv_top": 위 16 개 σ} (sv/<id>.npy 가 있으면)
         같은 id 가 여러 줄·여러 B1 폴더에 있으면 유한 score 인 줄 (폴더 순서 첫째, 그 폴더 안에서는 마지막) 과 그 폴더의 sv 를 씀.
         B1 폴더마다 condition.json (scores.jsonl 옆) 이 있어야 하고 서로 같아야 함, transform none·stride 0·지금 code 의 전처리,
         --model/--T/--fps/--window 를 주면 그 값과도 같아야 함 (다르면 exit 2).
  table: k 마다 Spearman (근사 대 정확 전체·정확 top-k), σ_i 상대 오차, 짝 결과 (b2_pairs·b2_compare 출력), 전체 video AUROC,
         video 당 시간·peak VRAM (근사 timing.csv 대 정확 B1 timing.csv) → B6_table.{csv,json}, B6.png
         python -m utils_local.physical_aware.b6_report table --list … --exact … --approx_dir … --pairs_dir … \
             --exact_timing T1 [T2 …] --ks 3,8,16 --out_prefix <dir>/B6
         유한한 score·σ 만 씀. timing 은 끊긴 줄을 버리고 (id, k) 마다 마지막 줄, 유한 score 가 있는 id 만.
         speedup_vs_exact(_bs1) = 같은 batch 크기의 평균끼리 (v1, 그대로), speedup_matched(_bs1) = 같은 video·같은 GPU·같은 batch 의
         공통 표본끼리 (v2 추가). batch_repeat_* = --approx_extra_dirs 의 같은 id·k 근사 score 와의 |차| (batch 크기에 따른 재현성).
  bytype verdict: 어떤 k 의 b2 판정이 예 → 예; 아니면 판단 불가 (또는 판정 파일 없음) 인 k 가 있으면 판단 불가; 아니면 아니오.
"""
import argparse
import csv
import json
import math
import os
import statistics

from utils_local.physical_aware.b2_compare import auroc, clean


def rankdata(x):
    """평균 순위 (동률은 평균), 1 부터."""
    order = sorted(range(len(x)), key=lambda i: x[i])
    r = [0.0] * len(x)
    i = 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for t in range(i, j + 1):
            r[order[t]] = (i + j) / 2 + 1
        i = j + 1
    return r


def pearson(a, b):
    n = len(a)
    if n < 2:
        return float("nan")
    ma, mb = statistics.fmean(a), statistics.fmean(b)
    sa = math.sqrt(sum((v - ma) ** 2 for v in a)); sb = math.sqrt(sum((v - mb) ** 2 for v in b))
    if sa == 0 or sb == 0:
        return float("nan")
    return sum((u - ma) * (v - mb) for u, v in zip(a, b)) / (sa * sb)


def spearman(a, b):
    return pearson(rankdata(a), rankdata(b))


def top_logsum(sv, k, eps=1e-8):
    """내림차순 σ 의 위 k 개 Σ log max(σ, eps)."""
    s = sorted((float(v) for v in sv), reverse=True)[:k]
    return sum(math.log(max(v, eps)) for v in s)


def fin(v):
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def read_best(path):
    """jsonl → {id: 줄}; 같은 id 가 여러 줄이면 유한 score 인 마지막 줄, 없으면 마지막 줄 (끊긴 줄 무시)."""
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(r, dict) or "id" not in r:
            continue
        if fin(r.get("score")) or not fin((out.get(r["id"]) or {}).get("score")):
            out[r["id"]] = r
    return out


def read_jsonl(path):
    out = {}
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        if "id" in r:
            out[r["id"]] = r
    return out


def merge_lists(lists):
    """여러 B1 목록 csv 의 줄 (dict) → 순서 유지 합집합 (같은 video 는 처음 것), fieldnames."""
    rows, seen, fields = [], set(), None
    for p in lists:
        with open(p, newline="") as f:
            rd = csv.DictReader(f)
            fields = fields or rd.fieldnames
            for r in rd:
                if r["video"] not in seen:
                    seen.add(r["video"]); rows.append(r)
    return rows, fields


def sv_name(item_id):  # measure.sv_name 과 같음
    return item_id.replace(os.sep, "__").replace("/", "__") + ".npy"


def check_exact_conditions(paths, model=None, T=None, fps=None, window=None):
    """B1 측정 폴더 (scores.jsonl 옆 condition.json) 들이 한 조건인지 → 문제 목록 (빈 목록 = 괜찮음)."""
    from utils_local.jepa_score import videos
    from utils_local.jepa_score import vjepa2_score as V
    want = {"transform": "none", "stride": 0, "preprocess": f"rgb={videos.RGB},resize={V.vjepa2_torch.RESIZE}"}
    for k, v in (("model", model), ("T", T), ("fps", fps), ("window", window)):
        if v is not None:
            want[k] = v
    bad, first = [], None
    for sp in paths:
        cp = os.path.join(os.path.dirname(os.path.abspath(sp)), "condition.json")
        if not os.path.exists(cp):
            bad.append(f"{cp} 없음"); continue
        c = json.load(open(cp))
        if first is None:
            first = (cp, c)
        elif c != first[1]:
            bad.append(f"{cp} 가 {first[0]} 와 다름: " + str({k: (first[1].get(k), c.get(k)) for k in set(c) | set(first[1]) if c.get(k) != first[1].get(k)}))
        d = {k: (c.get(k), v) for k, v in want.items() if (float(c[k]) != float(v) if k == "fps" and k in c else c.get(k) != v)}
        if d:
            bad.append(f"{cp} 가 근사 조건과 다름 (그곳, 여기): {d}")
    return bad


def check_exact_sources(paths, model_key=None, data_root=None):
    """B1 측정 폴더의 출처 (source.json: data_root·model_fingerprint; 없는 옛 폴더는 args*.json 의 data_root·model_key 경로) 가
    지금 근사의 --data_root·--model_key 와 같은지 → 문제 목록. 둘 다 주지 않으면 검사 안 함."""
    import glob
    from utils_local.jepa_score.measure import model_fingerprint, same_path
    if not model_key and not data_root:
        return []
    fp = model_fingerprint(model_key) if model_key else None
    bad = []
    for d in sorted({os.path.dirname(os.path.abspath(sp)) for sp in paths}):
        src = os.path.join(d, "source.json")
        if os.path.exists(src):
            s = json.load(open(src))
            if fp is not None and s.get("model_fingerprint") != fp:
                bad.append(f"{src}: 가중치 fingerprint 다름 (그곳 {s.get('model_fingerprint')}, 여기 {fp})")
            if data_root and not same_path(os.path.join(os.getcwd(), s.get("data_root") or ""), data_root) \
                    and not same_path(s.get("data_root"), data_root):
                bad.append(f"{src}: data_root 다름 (그곳 {s.get('data_root')}, 여기 {data_root})")
            continue
        args = sorted(glob.glob(os.path.join(d, "args*.json")))
        if not args:
            bad.append(f"{d}: source.json·args.json 없음 (출처 확인 불가)"); continue
        for ap_ in args:
            o = json.load(open(ap_))
            if model_key and not same_path(o.get("model_key"), model_key):
                bad.append(f"{ap_}: model_key 다름 (그곳 {o.get('model_key')}, 여기 {model_key})")
            if data_root and not same_path(o.get("data_root"), data_root):
                bad.append(f"{ap_}: data_root 다름 (그곳 {o.get('data_root')}, 여기 {data_root})")
    return bad


def cmd_merge(a):
    import numpy as np
    ks = [int(x) for x in a.ks.split(",")]
    bad = check_exact_conditions(a.exact, a.model, a.T, a.fps, a.window) + check_exact_sources(a.exact, a.model_key, a.data_root)
    if bad:
        raise SystemExit("[b6 merge] 오류: B1 정확 score 조건이 맞지 않음:\n  " + "\n  ".join(bad))
    rows, fields = merge_lists(a.lists)
    os.makedirs(os.path.dirname(os.path.abspath(a.out_list)), exist_ok=True)
    with open(a.out_list, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(rows)
    sv_dirs = a.sv_dirs or [None] * len(a.exact)
    pick = {}  # id → (줄, sv 폴더): 유한 score 인 첫 B1 폴더 (없으면 처음 나온 줄)
    for sp, sd in zip(a.exact, sv_dirs):
        for vid, r in read_best(sp).items():
            if vid not in pick or (fin(r.get("score")) and not fin(pick[vid][0].get("score"))):
                pick[vid] = (r, sd)
    n = 0
    with open(a.out_exact + ".tmp", "w") as o:
        for vid, (r, sd) in pick.items():
            rec = {"id": vid, "score": r.get("score") if fin(r.get("score")) else None}
            p = os.path.join(sd, sv_name(vid)) if sd else ""
            if p and os.path.exists(p):
                sv = np.load(p)
                rec["exact_top"] = {str(k): top_logsum(sv, k) for k in ks}
                rec["sv_top"] = [float(v) for v in sorted(sv.tolist(), reverse=True)[:max(ks)]]
            o.write(json.dumps(rec) + "\n"); n += 1
    os.replace(a.out_exact + ".tmp", a.out_exact)
    print(f"[b6 merge] 목록 {len(rows)} video → {a.out_list}; 정확 score {n} 줄 → {a.out_exact}")


def read_timing_map(paths, k=None, ids=None):
    """timing.csv 들 → {(id, batch_size): (batch_size, total_s, peak_vram_mib, hw)} (hw = "device|gpu"). 끊긴·숫자 아닌 줄은 버림,
    같은 (id, batch) 는 마지막 유효 줄 (재개 뒤 다시 잰 것; 다른 batch 로 잰 폴더는 따로 남음), ids 를 주면 그 id 만
    (유한 score 가 나온 측정만 세기)."""
    out = {}
    for p in paths:
        if not os.path.exists(p):
            continue
        with open(p, newline="") as f:
            for r in csv.DictReader(f):
                if k is not None and str(r.get("k")) != str(k):
                    continue
                try:
                    rec = (int(r.get("batch_size") or 1), float(r["total_s"]), float(r["peak_vram_mib"]),
                           f"{r.get('device') or ''}|{r.get('gpu') or ''}")
                except (KeyError, TypeError, ValueError):
                    continue
                if not (math.isfinite(rec[1]) and math.isfinite(rec[2])) or r.get("id") in (None, ""):
                    continue
                if ids is not None and r["id"] not in ids:
                    continue
                out[(r["id"], rec[0])] = rec
    return out


def read_timing(paths, k=None, ids=None):
    """timing.csv 들 → [(batch_size, total_s, peak_vram_mib)] (read_timing_map 의 값, (id, batch) 마다 하나)."""
    return [x[:3] for x in read_timing_map(paths, k, ids).values()]


def matched_timing(ex_map, ap_map, bs):
    """같은 video·같은 hw·batch bs 로 잰 공통 id → (정확 평균 s, 근사 평균 s, 개수, hw). hw 가 여럿이면 id 가 가장 많은 것."""
    by = {}
    for (i, b), x in ap_map.items():
        y = ex_map.get((i, b))
        if b == bs and y is not None and x[3] == y[3]:
            by.setdefault(x[3], []).append((i, b))
    if not by:
        return float("nan"), float("nan"), 0, None
    hw = sorted(by, key=lambda h: (-len(by[h]), h))[0]
    com = by[hw]
    return statistics.fmean(ex_map[i][1] for i in com), statistics.fmean(ap_map[i][1] for i in com), len(com), hw


def timing_at(tm, bs):
    """batch_size == bs 인 줄의 (평균 s/video, 최대 peak MiB, 개수); 없으면 (nan, nan, 0)."""
    sel = [(t, v) for b, t, v in tm if b == bs]
    if not sel:
        return float("nan"), float("nan"), 0
    return statistics.fmean(t for t, _ in sel), max(v for _, v in sel), len(sel)


def row_for(name, sc, exact, meta, pairs_json, detail_json, tm, bs, k=None):
    ids = [i for i in sc if i in exact and fin(sc[i]) and fin(exact[i].get("score"))]   # 정확과의 교집합 (상관·오차만)
    own = [i for i in sc if i in meta and fin(sc[i])]                                     # 이 방법의 유한 score 전체 (AUROC·개수)
    x = [sc[i] for i in ids]
    row = {"method": name, "k": k, "n_videos": len(own), "n_common_with_exact": len(ids),
           "spearman_vs_exact": spearman(x, [exact[i]["score"] for i in ids])}
    if k is not None:
        top = [i for i in ids if fin((exact[i].get("exact_top") or {}).get(str(k)))]
        row["spearman_vs_exact_topk"] = spearman([sc[i] for i in top], [exact[i]["exact_top"][str(k)] for i in top])
        errs = []
        for i in top:
            ap, ex = sc_sig.get((k, i)), (exact[i].get("sv_top") or [])[:k]
            if ap:
                errs += [abs(u - v) / v for u, v in zip(ap[:k], ex) if fin(u) and fin(v) and v > 0]
        row["sigma_relerr_median"] = statistics.median(errs) if errs else float("nan")
        row["mean_abs_diff_vs_exact_topk"] = statistics.fmean(abs(sc[i] - exact[i]["exact_top"][str(k)]) for i in top) if top else float("nan")
    pos = [sc[i] for i in own if meta[i]["label"] == "1"]; neg = [sc[i] for i in own if meta[i]["label"] == "0"]
    row["auroc_all_videos"] = auroc(pos, neg) if pos and neg else float("nan")
    P = json.load(open(pairs_json)) if os.path.exists(pairs_json) else {}
    D = json.load(open(detail_json)) if os.path.exists(detail_json) else {}
    row.update({"n_pairs": P.get("n_pairs"), "pairs_possible_gt_impossible": P.get("n_pos"), "mean_diff": P.get("mean_diff"),
                "sign_p": P.get("sign_p"), "wilcoxon_p": P.get("wilcoxon_p"),
                "b2_n_scene_complete": D.get("n_scene_complete"), "b2_auroc_complete": D.get("auroc"),
                "b2_sign_p_scene": D.get("sign_p"), "b2_verdict": D.get("verdict")})
    t, v, n = timing_at(tm, bs); t1, v1, n1 = timing_at(tm, 1)
    row.update({"timing_batch": bs, "time_s_per_video": t, "peak_vram_mib": v, "n_timed": n,
                "time_s_per_video_bs1": t1, "peak_vram_mib_bs1": v1, "n_timed_bs1": n1})
    return row


sc_sig = {}  # (k, id) -> 근사 σ 목록 (table 이 채움)
REPORT_VERSION = 2  # 2026-11-17: 유한값만·timing 중복/끊긴 줄 정리·matched speedup·batch 재현성·판단 불가 보존 (v1 의 수는 그대로)


def cmd_table(a):
    ks = [int(x) for x in a.ks.split(",")]
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    exact = {i: r for i, r in read_jsonl(a.exact).items() if i in meta}
    rows = []
    ex_ok = {i for i, r in exact.items() if fin(r.get("score"))}
    etm = read_timing_map(a.exact_timing, ids=ex_ok)
    et = [x[:3] for x in etm.values()]
    approx, atmm = {}, {}
    for k in ks:
        sp = os.path.join(a.approx_dir, f"k={k}", "scores.jsonl")
        rr = {i: r for i, r in read_best(sp).items() if i in meta} if os.path.exists(sp) else {}
        for i, r in rr.items():
            sc_sig[(k, i)] = r.get("sigmas")
        approx[k] = {i: (r.get("score") if fin(r.get("score")) else None) for i, r in rr.items()}
        ok = {i for i, v in approx[k].items() if v is not None}
        for d in a.approx_extra_dirs:  # timing 만 더 읽는 폴더: 그 폴더의 유한 score id
            ep = os.path.join(d, f"k={k}", "scores.jsonl")
            if os.path.exists(ep):
                ok |= {i for i, r in read_best(ep).items() if fin(r.get("score"))}
        atmm[k] = read_timing_map([os.path.join(d, f"k={k}", "timing.csv") for d in [a.approx_dir] + a.approx_extra_dirs], ids=ok)
    atm = {k: [x[:3] for x in m.values()] for k, m in atmm.items()}
    bs = a.timing_batch or max((b for tm in atm.values() for b, _, _ in tm), default=1, key=lambda b: sum(x[0] == b for tm in atm.values() for x in tm))
    ex_ids = {i: r["score"] for i, r in exact.items()}
    pd = a.pairs_dir
    rows.append(row_for("exact", ex_ids, exact, meta, f"{pd}/exact/B2_pairs.json", f"{pd}/exact/B2_detail.json", et, bs))
    for k in ks:
        rows.append(row_for(f"approx_k{k}", approx[k], exact, meta, f"{pd}/k={k}/B2_pairs.json", f"{pd}/k={k}/B2_detail.json", atm[k], bs, k=k))
        r = rows[-1]
        for sfx, b in (("", bs), ("_bs1", 1)):  # 같은 video·GPU·batch 의 공통 표본 (v2)
            te, ta, n, hw = matched_timing(etm, atmm[k], b)
            r.update({"time_s_per_video_matched" + sfx: ta, "exact_time_s_per_video_matched" + sfx: te, "n_matched" + sfx: n,
                      "matched_hw" + sfx: hw, "speedup_matched" + sfx: te / ta if n and ta > 0 else float("nan")})
        # 같은 id·k 를 다른 batch 로 다시 잰 폴더 (approx_extra_dirs) 와의 근사 score 차 = batch 에 따른 재현성
        diffs = []
        for d in a.approx_extra_dirs:
            ep = os.path.join(d, f"k={k}", "scores.jsonl")
            if os.path.exists(ep):
                diffs += [abs(approx[k][i] - v["score"]) for i, v in read_best(ep).items()
                          if fin(v.get("score")) and approx[k].get(i) is not None]
        r.update({"batch_repeat_n": len(diffs), "batch_repeat_absdiff_median": statistics.median(diffs) if diffs else float("nan"),
                  "batch_repeat_absdiff_max": max(diffs) if diffs else float("nan")})
    div = lambda x, y: x / y if y and not math.isnan(x) and not math.isnan(y) else float("nan")
    for r in rows:  # 같은 batch 크기끼리 비교 (v1: video·GPU 를 맞추지 않은 평균; 맞춘 값은 speedup_matched)
        for sfx in ("", "_bs1"):
            r["speedup_vs_exact" + sfx] = div(rows[0]["time_s_per_video" + sfx], r["time_s_per_video" + sfx])
            r["vram_ratio_vs_exact" + sfx] = div(r["peak_vram_mib" + sfx], rows[0]["peak_vram_mib" + sfx])
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    cols = list(rows[1].keys()) if len(rows) > 1 else list(rows[0].keys())
    for c in rows[0]:
        if c not in cols:
            cols.append(c)
    with open(a.out_prefix + "_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c) for c in cols})
    json.dump(clean({"rows": rows, "report_version": REPORT_VERSION,
                     "timing_note": "시간 = decode + 전처리 + 계산/B (s/video), VRAM = 그 batch 의 peak allocated. 정확 = B1 timing.csv. "
                                    "speedup_vs_exact(_bs1) = 같은 batch 크기의 평균끼리 (video·GPU 를 맞추지 않음, v1 값 그대로); "
                                    "speedup_matched(_bs1) = 같은 video·GPU·batch 의 공통 표본 (n_matched) 끼리"}),
              open(a.out_prefix + "_table.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot(rows, approx, exact, meta, ks, a.out_prefix + ".png")
    for r in rows:
        print(json.dumps(clean(r), ensure_ascii=False))
    return rows


def plot(rows, approx, exact, meta, ks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, len(ks) + 1, figsize=(4.2 * (len(ks) + 1), 3.8))
    by = {r["k"]: r for r in rows}
    for j, k in enumerate(ks):
        ids = [i for i in approx[k] if i in exact and fin(approx[k][i]) and fin(exact[i].get("score"))]
        for lab, c, nm in (("1", "tab:blue", "possible"), ("0", "tab:red", "impossible")):
            sel = [i for i in ids if meta[i]["label"] == lab]
            ax[j].scatter([exact[i]["score"] for i in sel], [approx[k][i] for i in sel], c=c, s=22, label=nm)
        r = by.get(k, {})
        ax[j].set_title(f"k={k}  Spearman {r.get('spearman_vs_exact', float('nan')):.2f}\n"
                        f"pairs {r.get('pairs_possible_gt_impossible')}/{r.get('n_pairs')} poss>imp, AUROC(all) {r.get('auroc_all_videos', float('nan')):.2f}",
                        fontsize=9)
        ax[j].set_xlabel("exact JEPA-SCORE (sum of 1024 log sigma)"); ax[j].set_ylabel(f"approx S_{k}")
        if j == 0:
            ax[j].legend(fontsize=8)
    names = [r["method"] for r in rows]; t = [r["time_s_per_video"] for r in rows]
    b = ax[-1].bar(names, t, color=["grey"] + ["tab:green"] * len(ks))
    ax[-1].set_yscale("log"); ax[-1].set_ylabel("s / video (log)"); ax[-1].set_title(f"time & peak VRAM per video (batch {rows[0].get('timing_batch')})", fontsize=9)
    for bb, r in zip(b, rows):
        ax[-1].text(bb.get_x() + bb.get_width() / 2, bb.get_height(), f"{r['time_s_per_video']:.1f}s\n{r['peak_vram_mib'] / 1024:.1f}GB",
                    ha="center", va="bottom", fontsize=7)
    ax[-1].tick_params(axis="x", labelsize=7)
    fig.tight_layout(); fig.savefig(path, dpi=120); plt.close(fig)


def group_stats(meta, score):
    """meta: video → 목록 줄, score: video → float. 짝 (b2_pairs) + complete quartet scene 부호 검정 + video AUROC."""
    from utils_local.physical_aware.b2_compare import scene_d, sign_summary
    from utils_local.physical_aware.b2_pairs import pairs_table, summarize
    rows = pairs_table(meta, score)
    P = summarize(rows)
    by = {}
    for vid, m in meta.items():
        if vid in score:
            by.setdefault(m["scene"], {"1": [], "0": []})[m["label"]].append({"pair": m.get("pair", ""), "score": score[vid]})
    quartet = sorted([("1", "0"), ("1", "1"), ("2", "0"), ("2", "1")])
    comp = {sc: x for sc, x in by.items() if sorted((r["pair"], lab) for lab in ("1", "0") for r in x[lab]) == quartet}
    S = sign_summary(scene_d(comp, "score"))
    pos = [score[v] for v, m in meta.items() if v in score and m["label"] == "1"]
    neg = [score[v] for v, m in meta.items() if v in score and m["label"] == "0"]
    pc = [r["score"] for x in comp.values() for r in x["1"]]; nc = [r["score"] for x in comp.values() for r in x["0"]]
    return {"n_videos": len(pos) + len(neg), "n_pairs": P["n_pairs"], "pairs_possible_gt_impossible": P["n_pos"],
            "pairs_impossible_gt_possible": P["n_neg"], "pair_acc": P["pair_acc"], "mean_diff": P["mean_diff"],
            "median_diff": P["median_diff"], "pair_sign_p": P["sign_p"], "pair_wilcoxon_p": P["wilcoxon_p"],
            "n_scene_complete": len(comp), "scene_possible_gt": S["pos_scene"], "scene_nonzero": S["nonzero"], "scene_sign_p": S["sign_p"],
            "auroc_all_videos": auroc(pos, neg), "auroc_complete": auroc(pc, nc)}


def direction(r):
    """'Possible' = score 가 타당 쪽이 높음 (평균 짝 diff > 0 이고 AUROC > 0.5), 'Impossible' = 반대, 'mixed' = 둘이 엇갈림."""
    d, a = r.get("mean_diff"), r.get("auroc_all_videos")
    if d is None or a is None or math.isnan(d) or math.isnan(a):
        return "n/a"
    return "Possible" if d > 0 and a > 0.5 else "Impossible" if d < 0 and a < 0.5 else "mixed"


def cmd_bytype(a):
    """전체·condition·difficulty·condition×difficulty 별 표 (k 마다) → <prefix>_bytype.{csv,json}, <prefix>.png."""
    from utils_local.physical_aware.b2_pairs import read_scores
    ks = [int(x) for x in a.ks.split(",")]
    meta = {r["video"]: r for r in csv.DictReader(open(a.list))}
    out, summ, verdicts, crit = [], [], {}, {}
    for k in ks:
        d = os.path.join(a.approx_dir, f"k={k}")
        sc = read_scores(os.path.join(d, "scores.jsonl"), set(meta))
        tm = read_timing([os.path.join(d, "timing.csv")], ids=set(sc))
        bs = max({b for b, _, _ in tm} or {1}, key=lambda b: sum(x[0] == b for x in tm))
        t, v, n = timing_at(tm, bs)
        groups = [("all", "all", meta)]
        for col in ("condition", "difficulty"):
            for val in sorted({m[col] for m in meta.values()}):
                groups.append((col, val, {i: m for i, m in meta.items() if m[col] == val}))
        for c in sorted({m["condition"] for m in meta.values()}):
            for df in sorted({m["difficulty"] for m in meta.values()}):
                sub = {i: m for i, m in meta.items() if m["condition"] == c and m["difficulty"] == df}
                if sub:
                    groups.append(("condition×difficulty", f"{c}|{df}", sub))
        for g, val, sub in groups:
            r = {"k": k, "group": g, "value": val, **group_stats(sub, {i: s for i, s in sc.items() if i in sub})}
            r["direction"] = direction(r)
            if g == "all":
                r.update({"n_listed": len(meta), "n_scored": len(sc), "timing_batch": bs, "time_s_per_video": t,
                          "peak_vram_mib": v, "n_timed": n})
            out.append(r)
        D = os.path.join(a.pairs_dir, f"k={k}", "B2_detail.json")
        verdicts[k] = json.load(open(D)).get("verdict") if os.path.exists(D) else None
        al = out[[i for i, r in enumerate(out) if r["k"] == k and r["group"] == "all"][0]]
        crit[f"k{k}"] = {c: al.get(c) for c in ("n_scored", "n_pairs", "pairs_possible_gt_impossible", "mean_diff", "pair_sign_p",
                                                  "n_scene_complete", "scene_possible_gt", "scene_sign_p", "auroc_all_videos",
                                                  "direction", "time_s_per_video", "peak_vram_mib")}
        crit[f"k{k}"]["b2_verdict"] = verdicts[k]
        f3 = lambda x: "nan" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.3g}"
        summ.append(f"k={k}: 높은 쪽 {al['direction']}, 짝 {al['pairs_possible_gt_impossible']}/{al['n_pairs']} 타당>위반 "
                    f"(평균 diff {f3(al['mean_diff'])}, 부호 p {f3(al['pair_sign_p'])}), scene {al['scene_possible_gt']}/{al['scene_nonzero']} "
                    f"(p {f3(al['scene_sign_p'])}), AUROC {f3(al['auroc_all_videos'])}, {f3(t)} s/video, {f3(v / 1024 if v == v else v)} GB")
    cols = list(out[0].keys())
    for r in out:
        cols += [c for c in r if c not in cols]
    os.makedirs(os.path.dirname(os.path.abspath(a.out_prefix)), exist_ok=True)
    with open(a.out_prefix + "_bytype.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in out:
            w.writerow({c: r.get(c) for c in cols})
    res = {"verdict": overall_verdict(verdicts.values()), "summary": "; ".join(summ),
           "criterion": crit, "rows": out, "report_version": REPORT_VERSION}
    json.dump(clean(res), open(a.out_prefix + "_bytype.json", "w"), ensure_ascii=False, indent=1, allow_nan=False)
    plot_bytype(out, ks, a.out_prefix + ".png")
    print(res["summary"])
    return res


def overall_verdict(vs):
    """k 마다 b2 판정 → 전체: 예 (어떤 k 가 예) > 판단 불가 (판단 불가·판정 없음인 k 가 있음) > 아니오."""
    vs = list(vs)
    if any(v == "예" for v in vs):
        return "예"
    if not vs or any(v != "아니오" for v in vs):
        return "판단 불가"
    return "아니오"


def plot_bytype(rows, ks, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(len(ks), 1, figsize=(12, 3.6 * len(ks)), squeeze=False)
    for j, k in enumerate(ks):
        rr = [r for r in rows if r["k"] == k and r["group"] != "condition×difficulty"]
        lab = [f"{r['value']}\n(n={r['n_pairs']})" for r in rr]
        acc = [r["pair_acc"] for r in rr]
        col = ["black" if r["group"] == "all" else "tab:blue" if r["group"] == "condition" else "tab:orange" for r in rr]
        ax[j][0].bar(range(len(rr)), acc, color=col)
        ax[j][0].axhline(0.5, color="grey", ls="--", lw=1)
        for i, r in enumerate(rr):
            ax[j][0].text(i, (acc[i] or 0) + 0.01, f"p={r['pair_sign_p']:.2g}\nAU={r['auroc_all_videos']:.2f}", ha="center", fontsize=7)
        ax[j][0].set_xticks(range(len(rr))); ax[j][0].set_xticklabels(lab, fontsize=8)
        ax[j][0].set_ylim(0, 1); ax[j][0].set_ylabel("P(possible > impossible) per pair")
        ax[j][0].set_title(f"approx JEPA-SCORE S_{k}: pair accuracy by group (black all, blue condition, orange difficulty)", fontsize=9)
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(); sub = ap.add_subparsers(dest="cmd", required=True)
    m = sub.add_parser("merge")
    m.add_argument("--lists", nargs="+", required=True); m.add_argument("--exact", nargs="+", required=True)
    m.add_argument("--sv_dirs", nargs="*", default=None); m.add_argument("--ks", default="3,8,16")
    m.add_argument("--out_list", required=True); m.add_argument("--out_exact", required=True)
    m.add_argument("--model", default=None, help="정확 B1 condition.json 의 model 이 이것이어야 함 (근사와 같은 가중치)")
    m.add_argument("--T", type=int, default=None); m.add_argument("--fps", type=float, default=None)
    m.add_argument("--window", default=None)
    m.add_argument("--model_key", default=None, help="근사가 쓰는 가중치 폴더: B1 source.json 의 fingerprint (옛 폴더는 args.json 경로) 와 같아야 함")
    m.add_argument("--data_root", default=None, help="근사가 쓰는 data 폴더: B1 의 data_root 와 같아야 함")
    t = sub.add_parser("table")
    t.add_argument("--list", required=True); t.add_argument("--exact", required=True); t.add_argument("--approx_dir", required=True)
    t.add_argument("--pairs_dir", required=True); t.add_argument("--exact_timing", nargs="*", default=[])
    t.add_argument("--ks", default="3,8,16"); t.add_argument("--out_prefix", required=True)
    t.add_argument("--approx_extra_dirs", nargs="*", default=[], help="timing 만 더 읽을 근사 폴더 (예: batch 1 시간 재기)")
    t.add_argument("--timing_batch", type=int, default=0, help="비교할 batch 크기 (0 = 근사 timing 에서 가장 많은 것)")
    b = sub.add_parser("bytype")
    b.add_argument("--list", required=True); b.add_argument("--approx_dir", required=True); b.add_argument("--pairs_dir", required=True)
    b.add_argument("--ks", default="8"); b.add_argument("--out_prefix", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "bytype":
        cmd_bytype(a); return
    if a.cmd == "merge":
        if a.sv_dirs and len(a.sv_dirs) != len(a.exact):
            ap.error("--sv_dirs 는 --exact 와 같은 개수")
        cmd_merge(a)
    else:
        cmd_table(a)


if __name__ == "__main__":
    main()
