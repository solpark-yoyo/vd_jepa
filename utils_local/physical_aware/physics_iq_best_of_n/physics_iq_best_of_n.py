"""Physics-IQ best-of-N 표 (CPU): verifier 마다 장면 안에서 후보 하나를 고르고 공식 original 식으로 합산.

  python -m utils_local.physical_aware.physics_iq_best_of_n.physics_iq_best_of_n --exp <exp> --scenes <scenes.csv> --n_cand 8 --scores_dir <exp>/record/scores --score_state <exp>/record/score_state.txt --metrics videomae,voe,… [--n_boot 10000]

선택: verifier 점수는 클수록 위반 → 장면 안 argmin (같은 값이면 앞 후보 = k 가 작은 쪽). 점수가 하나라도 빠지거나 유한하지 않으면 멈춤 (exit 3), 파일이 아예 없으면 그 행은 '없음'.
  VoE (ours)       s4·s8·s12 각각의 장면 안 순위 (작을수록 1, 동점 평균) 의 평균. (voe_mean 열은 쓰지 않음)
  GEOPHYS          backbone 마다 점수 열 하나 (GEO_COLS). 공개 code 의 best-of-N 규칙 (baselines/GeoPhys geophys/{verify,select,ensemble}.py) = member 마다 장면 안 정규화 → 합 → argmin
                   (설정별 fusion: rank · sumz_scale · sumz_mad). 공개 설정의 member 는 수십 개 (신호·층·전처리) 이고 우리는 backbone 당 하나라 공개 결과의 재현이 아님.
                   OR·Majority 는 공개 code 에 best-of-N 판이 없어 (논문 표에만 있는 이름) 아래는 우리가 정한 정의:
    fuse (sumz)    공식 fuse(…, 'sumz_scale'): z_scale 의 합이 가장 작은 후보.
    OR             후보마다 |z| 가 가장 큰 backbone 의 z (부호 그대로) 를 점수로 → argmin. 가장 확신하는 backbone 하나를 따름 (detection 의 argmax|z| 를 후보 하나에 적용).
    Majority       backbone 마다 z 가 가장 작은 후보에 한 표 → 표가 가장 많은 후보, 동점이면 fuse (sumz) 가 작은 쪽 (공식 by_cell 의 '표 → 동점은 합' 순서).
  Random           (mean) 후보 평균 = 무작위 선택의 기댓값, (pick) 고정 seed 로 하나.
  Oracle           영상별 piq_raw 의 argmax. 합산 점수 (평균들의 비) 를 최대로 하는 선택이 아니므로 합산 점수의 상한이라고 하지 않음.
유한성: 영상별 piq_raw 가 유한하지 않은 장면 (take 사이 variance IoU 가 0 등), 합산·bootstrap 표본의 분모가 0 이하거나 유한하지 않으면 0–100 으로 자르기 전에 멈춤 (exit 3).
점수 확인: <metric>/items 의 video_sha 가 지금 영상과 같고 csv 가 그 item 들보다 오래되지 않아야 씀 (아니면 exit 3 → score 다시).
  score_state.txt 의 metric 목록이 --metrics 와 같아야 하고, ok 인 것만 쓴다 (skip·목록 밖 csv 는 있어도 안 씀; ok 인데 csv 가 없으면 멈춤). 공식 지표는 지금 실제 영상·mask·공식 code·fps 의 지문과 다시 맞춰 본다.
합산: variance 는 공식처럼 소수 4 자리 (var_sp 만 5 자리), PhysIQ 는 자른 뒤 2 자리로 반올림 — 점 추정과 bootstrap 표본에 같게. bootstrap 표본의 시점 수는 같지 않을 수 있어 시점 구분 없이 평균.
  Sp·SpT·W.Sp IoU·MSE = 고른 영상의 평균, PhysIQ = official_eval.piq (평균값들) 을 0–100 으로 자른 것. 시점 수가 같으면 (scenes 가 보장) 공식 calculate_iq_score 와 같은 식.
  공식 함수는 scenario 마다 시점 3 개를 요구 → 시점별로 셋씩 묶은 가짜 scenario 행을 만들어 그대로 부르고 차이를 적음 (official_fn).
CI: scenario 를 cluster 로 한 bootstrap (장면 66 개면 scenario 가 모두 달라 장면 bootstrap 과 같음), 같은 표본으로 방법 − Baseline (paired) 95 % 백분위. sign test: 장면별 차이의 부호 (같으면 뺌), 양쪽 이항.
Spearman: verifier 점수 (클수록 위반) 대 piq_raw → 좋은 verifier 는 음수. 장면 안 평균 (N 개 후보) 과 전체 묶음 (pooled; 장면 난이도가 섞임, 순위·융합 점수는 장면 안에서만 뜻이 있어 빼고 raw 열만).
출력: results/physics_iq_best_of_n.{md,csv}, eval/{selection.csv,spearman.csv}
"""
import argparse
import importlib.util
import json
import os
import sys
import tempfile

import numpy as np

from utils_local.common import shard as SH
from utils_local.physical_aware.detection_metric.score import item_name
from utils_local.physical_aware.physics_iq_best_of_n import gen as GEN
from utils_local.physical_aware.physics_iq_best_of_n import official_eval as OE
from utils_local.physical_aware.physics_iq_best_of_n import scenes as SC

GEO_COLS = {"geo_dinov2": "12|direct|angcons", "geo_cornet": "IT|direct|speedstd", "geo_vonenet": "vone_block|direct|accel", "geo_dinov3": "18|direct|angcons"}   # layer|prep|signal (여기 한 곳)
RAW_COLS = {"videomae": ("score",), "wm_vitg": ("score",), "wm_vitl": ("score",), "voe": ("s4", "s8", "s12"), **{m: (c,) for m, c in GEO_COLS.items()}}
OFFICIAL_ROUND = {"var_mse": 4, "var_st": 4, "var_sp": 5, "var_wsp": 4}          # calculate_iq_score 의 반올림 자리
TABLE = ("sp", "st", "wsp", "mse", "piq")
HEAD = ("Sp IoU ↑", "SpT IoU ↑", "W.Sp IoU ↑", "MSE ↓", "PhysIQ score ↑")
# † 사용자가 준 값 (arXiv 2606.20707 Table 2, Wan2.1 14B I2V, 198 장면 전체; 원문과 다시 맞춰 보지 않음)
PAPER = (("Baseline", 18.9), ("VideoMAE", 11.0), ("WMReward", 33.1), ("GeoPhys", 34.0), ("Oracle", 39.7))


def ensemble():
    """공식 geophys/ensemble.py 만 읽음 (package __init__ 은 torch 를 부름)."""
    p = os.path.join(SC.ROOT, "baselines", "GeoPhys", "geophys", "ensemble.py")
    sp = importlib.util.spec_from_file_location("geophys_ensemble_official", p); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m)
    return m


# ---------------------------------------------------------------- 선택 규칙 (X: [장면, 후보], 클수록 위반)
def rank_mean(Xs):
    from scipy.stats import rankdata
    return np.mean([rankdata(X, axis=1) for X in Xs], 0)


def geo_scores(Xs):
    """{규칙: [장면, 후보] 점수 (작을수록 타당)} — Xs = backbone 마다 [장면, 후보]."""
    E = ensemble(); Z = np.stack([E.z_scale(np.asarray(X, float)) for X in Xs])
    fuse = E.fuse(Xs, "sumz_scale")
    b = np.abs(Z).argmax(0)
    s_or = np.take_along_axis(Z, b[None], 0)[0]
    votes = np.zeros(fuse.shape)
    for z in Z:
        votes[np.arange(len(z)), z.argmin(1)] += 1
    rank = fuse.argsort(1).argsort(1) / fuse.shape[1]                 # < 1 → 표가 같을 때만 순서를 정함
    return {"fuse": fuse, "or": s_or, "majority": -votes + rank}


def die(msg):
    print(f"[table] {msg}", file=sys.stderr, flush=True); raise SystemExit(3)


def read_state(path, metrics):
    """{metric: ok|skip}; 목록이 다르거나 파일이 없으면 멈춤."""
    if not os.path.isfile(path):
        die(f"{path} 없음 (score 단계가 끝나지 않음) → score 를 다시")
    with open(path, encoding="utf-8") as f:
        st = dict(x.split() for x in f if x.strip())
    if set(st) != set(metrics) or not set(st) <= set(RAW_COLS) or not set(st.values()) <= {"ok", "skip"}:
        die(f"{path} 의 metric {sorted(st.items())} 이 이번 목록 {sorted(metrics)} 과 다름 → score 를 다시")
    return st


def load_scores(scores_dir, metric, vids, shape, shas):
    """{열: [장면, 후보]} 또는 파일이 없으면 None."""
    p = os.path.join(scores_dir, f"{metric}.csv")
    if not os.path.isfile(p):
        return None
    by = {r["video"]: r for r in SC.read_csv(p)}; out, t = {}, os.path.getmtime(p)
    for v in vids:
        q = os.path.join(scores_dir, metric, "items", item_name(v))
        if not os.path.isfile(q) or os.path.getmtime(q) > t:
            die(f"{p}: {v} 의 item 이 없거나 csv 보다 새것 → score 를 다시")
        with np.load(q, allow_pickle=False) as z:
            if str(z["video_sha"]) != shas[v]:
                die(f"{p}: {v} 가 채점 뒤 바뀜 → score 를 다시")
    for c in RAW_COLS[metric]:
        try:
            x = np.array([float(by[v][c]) for v in vids])
        except KeyError as e:
            die(f"{p}: 열 또는 영상 {e} 없음")
        if not np.isfinite(x).all():
            die(f"{p}: 열 {c} 에 유한하지 않은 값")
        out[c] = x.reshape(shape)
    return out


# ---------------------------------------------------------------- 합산·통계
def weights(clusters, n_boot, seed=0):
    """[n_boot, 장면] 가중치: cluster (scenario) 를 되뽑은 횟수."""
    u, inv = np.unique(clusters, return_inverse=True)
    return np.random.default_rng(seed).multinomial(len(u), np.full(len(u), 1 / len(u)), n_boot)[:, inv].astype(float)


def agg(M, W):
    """M {열: [장면]}, W [B, 장면] → {sp, st, wsp, mse, piq} [B]"""
    m = {k: W @ M[k] / W.sum(1) for k in OE.VALS}
    m.update({k: np.round(m[k], d) for k, d in OFFICIAL_ROUND.items()})
    den = np.stack([m[k] for k in ("var_st", "var_sp", "var_wsp")])
    if not (np.isfinite(den).all() and (den > 0).all()):
        die("합산 또는 bootstrap 표본의 variance 분모가 0 이하거나 유한하지 않음")
    m["piq"] = OE.piq(m)
    if not np.isfinite(m["piq"]).all():
        die("합산 또는 bootstrap 표본의 점수가 유한하지 않음")
    m["piq"] = np.round(np.clip(m["piq"], 0, 100), 2)
    return {k: m[k] for k in TABLE}


def take(D, sel):
    """sel [장면] 후보 번호, None = 후보 평균"""
    return {k: (X.mean(1) if sel is None else X[np.arange(len(X)), sel]) for k, X in D.items()}


def official_fn(sel, views, vids, raw):
    """공식 calculate_iq_score 를 그대로 (시점마다 하나씩 셋을 묶은 가짜 scenario 행). 시점 수가 다르거나 후보 평균이면 None."""
    if sel is None or len({sum(v == w for v in views) for w in SC.VIEWS}) != 1:
        return None
    import pandas as pd
    _, _, S = OE.official()
    by = {w: [i for i, v in enumerate(views) if v == w] for w in SC.VIEWS}; rows = []
    for t in range(len(by[SC.VIEWS[0]])):
        r = {"scenario": f"group_{t}"}
        for w in SC.VIEWS:
            i = by[w][t]; val = raw[vids[i][sel[i]]]["val"]
            r.update({f"{OE.KEYS[k]}_{w}": val[k] for k in OE.VALS})
        rows.append(r)
    with tempfile.TemporaryDirectory(prefix="piq_") as td:
        p = os.path.join(td, "m.csv"); pd.DataFrame(rows).to_csv(p, index=False)
        return float(S.calculate_iq_score(p)[0])


def sign_test(d, bigger=True):
    from scipy.stats import binomtest
    d = np.asarray(d); d = d[np.isfinite(d) & (d != 0)]
    w = int((d > 0).sum()); w = w if bigger else len(d) - w
    return w, len(d) - w, (binomtest(w, len(d), 0.5).pvalue if len(d) else 1.0)


def spearman(X, Y):
    """장면 안 평균 ρ (상수 장면은 뺌), 쓴 장면 수"""
    from scipy.stats import spearmanr
    r = [spearmanr(x[f], y[f]).statistic for x, y in zip(X, Y) for f in [np.isfinite(y)] if f.sum() > 2 and np.ptp(x[f]) > 0 and np.ptp(y[f]) > 0]
    return (float(np.mean(r)) if r else float("nan")), len(r)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", required=True); ap.add_argument("--scenes", required=True); ap.add_argument("--n_cand", type=int, default=16)
    ap.add_argument("--scores_dir", required=True); ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--data_root", default=os.path.join(SC.ROOT, "datasets", "PhysicsIQ")); ap.add_argument("--fps", type=int, default=24)
    ap.add_argument("--metrics", required=True, help="이 실험의 metric 목록 (쉼표·빈칸); --score_state 의 목록과 같아야 함")
    ap.add_argument("--score_state", required=True, help="score 단계가 끝나며 쓴 파일 (줄마다 '<metric> ok|skip')")
    SC.add_out_args(ap)
    a = ap.parse_args(argv); SC.check_out(a, a.exp)
    state = read_state(a.score_state, a.metrics.replace(",", " ").split())
    sc = SC.read_csv(a.scenes); n, N = len(sc), a.n_cand
    vids = [[GEN.cand_video(s["gen_name"], k) for k in range(N)] for s in sc]; flat = [v for r in vids for v in r]
    ev = os.path.join(a.exp, "eval"); cand = {r["video"]: r for r in SC.read_csv(os.path.join(ev, "candidate_scores.csv"))}
    if any(v not in cand for v in flat):
        die("candidate_scores.csv 에 빠진 후보가 있음 → eval 단계를 먼저")
    raw = {r["id"]: r for r in SH.read_jsonl(os.path.join(ev, "raw.jsonl")) if "val" in r}
    shas = {v: OE.sha(os.path.join(a.exp, "results", "cand", v)) for v in flat}
    code = OE.code_fp(a.fps)
    try:
        sfp = {s["gen_name"]: OE.scene_fp(s, a.data_root, a.fps, code) for s in sc}
    except FileNotFoundError as e:
        die(f"실제 영상·mask 없음: {e.filename}")
    old = [v for s, vs in zip(sc, vids) for v in vs if v not in raw or not raw[v].get("fp") == cand[v].get("fp") == OE.item_fp(sfp[s["gen_name"]], shas[v])]
    if old:
        die(f"공식 지표가 지금 영상·실제 영상·code 의 것이 아님 {len(old)} 개 (예 {old[0]}) → eval 단계를 다시")
    D = {k: np.array([float(cand[v][k]) for v in flat]).reshape(n, N) for k in OE.VALS + ("piq_raw",)}
    Y = D["piq_raw"]; bad = [s["gen_name"] for s, y in zip(sc, Y) if not np.isfinite(y).all()]
    if bad:
        die(f"영상별 점수가 유한하지 않은 장면 {len(bad)} 개: {bad}")
    L = {m: load_scores(a.scores_dir, m, flat, (n, N), shas) if state.get(m) == "ok" else None for m in RAW_COLS}
    gone = [m for m, x in state.items() if x == "ok" and L[m] is None]
    if gone:
        die(f"score_state 는 ok 인데 csv 가 없음: {gone} → score 를 다시")
    geo = [m for m in GEO_COLS if L[m]]
    G = geo_scores([L[m][GEO_COLS[m]] for m in geo]) if geo else {}
    one = lambda m: L[m] and next(iter(L[m].values()))
    voe = rank_mean(list(L["voe"].values())) if L["voe"] else None
    S = {"+ VideoMAE": one("videomae"), "+ WMReward (ViT-g)": one("wm_vitg"), "+ WMReward (ViT-L)": one("wm_vitl"), "+ GEOPHYS (OR)": G.get("or"),
         "+ GEOPHYS (Majority)": G.get("majority"), "+ GEOPHYS (fuse, sumz)": G.get("fuse"), "+ ours (VoE)": voe}
    P = {"Baseline (k=0)": np.zeros(n, int), "Random (mean over candidates)": None, f"Random (pick, seed {a.seed})": np.random.default_rng(a.seed).integers(0, N, n)}
    P.update({k: (X if X is None else X.argmin(1)) for k, X in S.items()})
    P["Oracle (per-video piq_raw max)"] = Y.argmax(1)
    missing = [k for k, X in S.items() if X is None]
    W = weights([s["scenario"] for s in sc], a.n_boot, a.seed); one_w = np.ones((1, n))
    base = take(D, P["Baseline (k=0)"]); bp, bb = agg(base, one_w), agg(base, W); out, maxdiff = [], 0.0
    for name, sel in P.items():
        r = {"method": name}
        if name not in missing:
            M = take(D, sel); pt, bt = agg(M, one_w), agg(M, W); of = official_fn(sel, [s["view"] for s in sc], vids, raw)
            r.update({"official_fn": of, "piq_mean_per_video": float(M["piq_raw"].mean())})
            maxdiff = max(maxdiff, abs(of - float(pt["piq"][0]))) if of is not None else maxdiff
            for k in TABLE:
                d = bt[k] - bb[k]; lo, hi = np.percentile(d, [2.5, 97.5]); src = "piq_raw" if k == "piq" else k
                w, l, p = sign_test(M[src] - base[src], bigger=k != "mse")
                r.update({k: float(pt[k][0]), f"{k}_delta": float(pt[k][0] - bp[k][0]), f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_win": w, f"{k}_loss": l, f"{k}_sign_p": p})
        out.append(r)
    res = os.path.join(a.exp, "results"); cols = list(dict.fromkeys(k for r in out for k in r))
    SC.atomic_csv(os.path.join(res, "physics_iq_best_of_n.csv"), cols, out)
    SC.atomic_csv(os.path.join(ev, "selection.csv"), ["gen_name", "method", "k"],
                  [{"gen_name": s["gen_name"], "method": m, "k": int(sel[i])} for m, sel in P.items() if sel is not None for i, s in enumerate(sc)])
    sp = []
    for m, d in L.items():
        for c, X in (d or {}).items():
            (w, nw), f = spearman(X, Y), np.isfinite(Y)
            from scipy.stats import spearmanr
            sp.append({"score": f"{m}:{c}", "within_scene": w, "n_scenes": nw, "pooled": float(spearmanr(X[f], Y[f]).statistic), "n_pooled": int(f.sum())})
    for m, X in {"VoE rank mean": voe, **{f"GEOPHYS {k}": v for k, v in G.items()}}.items():
        if X is not None:
            w, nw = spearman(X, Y); sp.append({"score": m, "within_scene": w, "n_scenes": nw, "pooled": "", "n_pooled": ""})
    SC.atomic_csv(os.path.join(ev, "spearman.csv"), ["score", "within_scene", "n_scenes", "pooled", "n_pooled"], sp)

    f3 = lambda r, k: "-" if k not in r else (f"{r[k]:.2f}" if k == "piq" else f"{r[k]:.4f}")
    cf_p = os.path.join(a.exp, "record", "gen", "gen_conf.json"); cf = json.load(open(cf_p)) if os.path.isfile(cf_p) else {}
    md = [f"# Physics-IQ best-of-N ({n} 장면-시점 × N = {N}, Wan2.2-TI2V-5B I2V, {cf.get('H', '?')}×{cf.get('W', '?')}×{cf.get('T', '?')})", "",
          f"- 점수 = 공식 original 식을 이 {n} 장면에 적용 (198 장면 공식 점수가 아님). 공식 calculate_iq_score 와의 최대 차이 {maxdiff:.3f} 점.",
          f"- GEOPHYS 에 쓴 backbone {len(geo)} 개: {', '.join(f'{m} [{GEO_COLS[m]}]' for m in geo) or '없음'}" + (f"; 없는 것: {', '.join(m for m in GEO_COLS if m not in geo)}" if len(geo) < len(GEO_COLS) else ""),
          f"- 점수를 쓰지 않은 행 (목록 밖·건너뜀): {', '.join(missing) or '없음'}.",
          "- OR·Majority·fuse 의 정의는 code 머리말 (우리 정의; 공개 code 의 best-of-N 은 fuse 식). Oracle 은 영상별 점수가 가장 큰 후보 (합산 점수의 상한이라는 뜻이 아님).", "",
          "| Method | " + " | ".join(HEAD) + " | 영상별 점수 평균 |", "|---|" + "---:|" * (len(HEAD) + 1)]
    md += [f"| {r['method']} | " + " | ".join(f3(r, k) for k in TABLE) + f" | {r['piq_mean_per_video']:.2f} |" if "piq" in r else f"| {r['method']} | " + " | ".join("-" * 6) + " |" for r in out]
    md += [f"| † {m} (Wan2.1 14B I2V) | - | - | - | - | {v:.1f} | - |" for m, v in PAPER]
    md += ["", "† arXiv 2606.20707 Table 2 의 인용 값 (다른 생성 모델·198 장면; 이 표와 직접 비교 아님, 원문과 다시 맞춰 보지 않음).", "",
           f"## Baseline 과의 차이 (paired bootstrap 95 % CI, {a.n_boot} 회, scenario cluster; sign test 는 장면별 승/패, 양쪽 p)", "",
           "| Method | " + " | ".join("Δ " + h for h in HEAD) + " | PhysIQ 승/패 | PhysIQ sign p |", "|---|" + "---:|" * (len(HEAD) + 2)]
    md += [f"| {r['method']} | " + " | ".join(f"{r[k + '_delta']:+.{2 if k == 'piq' else 4}f} [{r[k + '_lo']:+.{2 if k == 'piq' else 4}f}, {r[k + '_hi']:+.{2 if k == 'piq' else 4}f}]" for k in TABLE)
           + f" | {r['piq_win']}/{r['piq_loss']} | {r['piq_sign_p']:.3g} |" for r in out[1:] if "piq" in r]
    md += ["", "다른 열의 sign test 는 csv (<열>_win·_loss·_sign_p; MSE 는 작아진 장면이 승).", "", "## Spearman (verifier 점수 대 영상별 PhysIQ 점수; 점수는 클수록 위반이라 음수가 좋음)", "",
           "| 점수 | 장면 안 평균 ρ | 장면 수 | pooled ρ |", "|---|---:|---:|---:|"]
    md += [f"| {r['score'].replace('|', '·')} | {r['within_scene']:.3f} | {r['n_scenes']} | " + (f"{r['pooled']:.3f}" if r["pooled"] != "" else "-") + " |" for r in sp]
    p = os.path.join(res, "physics_iq_best_of_n.md"); tmp = f"{p}.tmp.{os.getpid()}"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    os.replace(tmp, p); print(f"[Done] physics_iq_best_of_n → {p}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
