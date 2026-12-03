"""V-JEPA 2 특징으로 만든 새 물리 proxy 대 VideoPhy PC Spearman (2026-11-29 사용자: V-JEPA 인용 연구 기반 score 를 만들어 PC 상관을 보자).

입력은 이미 잰 것만 (GPU 없음): jepa_score.measure 의 record (<vjs>/scores.jsonl 의 score·frame_diff·png_bpp, <vjs>/emb/<id>.npy = 영상의 mean token
embedding [1024], 같은 clip 구간·T16 fps 4) 와 proxy_pc_spearman table 의 PC (eval/<db>/videophy/videophy_per_video.csv).

새 proxy (값이 클수록 타당으로 봄; 어느 것도 PC 를 학습·조정에 쓰지 않음):
  vjs_motion   Full VJS 에서 움직임 (frame_diff) 을 뺀 것: DB 안에서 rank(VJS) 를 rank(frame_diff) 에 1 차 회귀한 잔차
               (2026-11-29 분석: 실영상 VJS–PC 상관은 움직임 통제 시 사라짐 → 움직임과 무관한 부분만 남김)
  vjs_mot_tex  같은 잔차, 움직임 + 질감 (png_bpp) 두 변수 회귀
  probe_ip2    PhyProbe 식 (frozen V-JEPA 2 특징 + 작은 head, pairwise ranking) 의 축소판: IntPhys 2 짝 (같은 장면 Possible·Impossible)
               의 emb 차이로 L2 logistic 선형 head 를 학습 (Possible > Impossible) → 점수 = w·표준화 emb. 라벨은 IntPhys 2 의 물리 정답 (PC 아님),
               평가 DB 와 다른 data. 장면 5-fold CV 짝 정답률을 sanity 로 기록.
  real_dist    JEDi 식 (V-JEPA 특징 분포) 의 영상 단위 변형: OpenVid 실영상 emb 분포 (평균·Ledoit–Wolf 축소 공분산) 까지 Mahalanobis 거리의 음수
               (실영상 분포에 가까울수록 높음). OpenVid 영상 자신은 leave-one-out (자기 자신을 뺀 분포).
비교용 기존 행: full_vjs, wmreward (proxy_pc_spearman 표 json 에서 그대로).

  python -m utils_local.physical_aware.vjepa_feat_scores run --db100 <db100 결과 폴더> --ip2 <leading_sgv_intphys2_pairs 결과 폴더> --out_dir <eval 폴더>
         [--dbs gen,openvid] [--l2 1.0] [--n_perm 10000]
출력 (tmp → rename, 매번 다시; CPU 몇 초): <out_dir>/<db>/vjepa_feat_videos.csv (영상별 값), <out_dir>/vjepa_feat_scores.json (ρ·순열 p·probe CV),
  <out_dir>/vjepa_feat_table.{csv,md} (행 = proxy, 열 = DB).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats

from utils_local.jepa_score.sv_trunc import sv_name
from utils_local.physical_aware.proxy_pc_spearman import MIN_N_SIG, N_PERM, _atomic, _rows, read_pc, read_vjs_rows, spearman

LABEL = {"full_vjs": "Full VJS", "wmreward": "WMReward", "vjs_motion": "VJS | 움직임 통제", "vjs_mot_tex": "VJS | 움직임·질감 통제",
         "probe_ip2": "V-JEPA probe (IntPhys 2 학습)", "real_dist": "실영상 특징 분포 거리 (JEDi 식)"}
DBNAME = {"gen": "생성형", "openvid": "OpenVid (실영상)"}


def emb_path(vjs_dir, vid):
    return os.path.join(vjs_dir, "emb", sv_name(vid))


def load_db(vjs_dir, list_csv, pc_csv=None):
    """영상 목록 순서대로 (video, emb, score, frame_diff, png_bpp[, pc]). 하나라도 빠지면 멈춤."""
    vids = [r["video"] for r in _rows(list_csv)]
    rows = read_vjs_rows(vjs_dir)
    pc = read_pc(pc_csv) if pc_csv else {}
    out, miss = [], []
    for v in vids:
        p = emb_path(vjs_dir, v); r = rows.get(v)
        if r is None or not os.path.exists(p) or (pc_csv and os.path.basename(v) not in pc):
            miss.append(v); continue
        e = np.load(p).astype(np.float64)
        if e.ndim != 1 or not np.all(np.isfinite(e)):
            raise SystemExit(f"[vjepa_feat] emb 가 잘못됨: {p} {e.shape}")
        out.append({"video": v, "emb": e, "full_vjs": float(r["score"]), "frame_diff": float(r["frame_diff"]), "png_bpp": float(r["png_bpp"]),
                    **({"pc": pc[os.path.basename(v)]} if pc_csv else {})})
    if miss:
        raise SystemExit(f"[vjepa_feat] {list_csv}: VJS·emb·PC 가 빠진 영상 {len(miss)} 개 {miss[:3]} → 앞 단계를 먼저")
    return out


def rank_resid(y, xs):
    """rank(y) 를 rank(x…) 와 절편에 최소제곱 회귀한 잔차 (DB 안에서만; PC 안 씀)."""
    Y = stats.rankdata(y)
    X = np.column_stack([np.ones(len(Y))] + [stats.rankdata(x) for x in xs])
    beta, *_ = np.linalg.lstsq(X, Y, rcond=None)
    return Y - X @ beta


def fit_logistic(X, y, l2, iters=200):
    """L2 logistic (절편 없음: 짝 차이 특징은 부호 대칭) 을 Newton 법으로. X [n, d], y ∈ {0,1}."""
    w = np.zeros(X.shape[1])
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ w))
        g = X.T @ (p - y) + l2 * w
        Hm = (X * (p * (1 - p))[:, None]).T @ X + l2 * np.eye(X.shape[1])
        step = np.linalg.solve(Hm, g); w -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return w


def pair_design(ip):
    """IntPhys 2 짝 → (차이 특징, 라벨): 장면마다 Possible − Impossible (라벨 1) 과 그 반대 (라벨 0) 둘 다 (부호 대칭)."""
    scenes = {}
    for r in ip:
        scenes.setdefault(r["scene"], {})[r["label"].split("_")[-1]] = r
    pairs = [(s, d["Possible"], d["Impossible"]) for s, d in sorted(scenes.items()) if set(d) == {"Possible", "Impossible"}]
    if len(pairs) < 10:
        raise SystemExit(f"[vjepa_feat] IntPhys 2 짝이 {len(pairs)} 개뿐")
    return pairs


def train_probe(pairs, mu, sd, l2):
    D = np.array([(p["emb"] - q["emb"]) / sd for _, p, q in pairs])
    X = np.vstack([D, -D]); y = np.r_[np.ones(len(D)), np.zeros(len(D))]
    return fit_logistic(X, y, l2)


def probe_cv(pairs, mu, sd, l2, k=5, seed=0):
    """장면 k-fold: 학습에 없던 장면의 짝에서 w·(Possible − Impossible) > 0 인 비율."""
    idx = np.random.default_rng(seed).permutation(len(pairs)); hit = 0
    for f in range(k):
        te = set(idx[f::k].tolist())
        w = train_probe([p for i, p in enumerate(pairs) if i not in te], mu, sd, l2)
        hit += sum(float(((pairs[i][1]["emb"] - pairs[i][2]["emb"]) / sd) @ w) > 0 for i in te)
    return hit / len(pairs)


def ledoit_wolf(X):
    """Ledoit–Wolf (2004) 축소 공분산: (1−δ)S + δ·μI, μ = tr(S)/d (sklearn.covariance.ledoit_wolf 와 같은 식)."""
    n, d = X.shape; Xc = X - X.mean(0); S = Xc.T @ Xc / n; mu = np.trace(S) / d
    d2 = np.sum((S - mu * np.eye(d)) ** 2)
    # Σ_k ||x_k x_kᵀ − S||_F² = Σ_k ||x_k||⁴ − n·||S||_F² (Σ_k x_kᵀ S x_k = n·tr(S²)) → d×d 외적을 만들지 않음
    b2 = min(d2, (np.sum(np.sum(Xc ** 2, 1) ** 2) - n * np.sum(S ** 2)) / n ** 2)
    delta = b2 / d2 if d2 > 0 else 1.0
    return (1 - delta) * S + delta * mu * np.eye(d), delta


def real_dist(emb, ref, loo_self=False):
    """emb [m, d] 의 ref [n, d] 분포까지 Mahalanobis 거리의 음수. loo_self: emb == ref (같은 순서) 면 i 번째는 i 를 뺀 분포로."""
    out = []
    for i, e in enumerate(emb):
        R = np.delete(ref, i, axis=0) if loo_self else ref
        C, _ = ledoit_wolf(R); diff = e - R.mean(0)
        out.append(-float(math.sqrt(max(diff @ np.linalg.solve(C, diff), 0.0))))
    return np.array(out)


def cmd_run(a):
    dbs = [d for d in a.dbs.split(",") if d]
    for d in dbs:
        if d not in DBNAME:
            raise SystemExit(f"[vjepa_feat] --dbs 는 gen·openvid: {d}")
    ip = load_db(os.path.join(a.ip2, "record/intphys2/vjs"), os.path.join(a.ip2, "record/intphys2/list.csv"))
    for r, lr in zip(ip, _rows(os.path.join(a.ip2, "record/intphys2/list.csv"))):
        r["scene"], r["label"] = lr["scene"], lr["label"]
    pairs = pair_design(ip)
    E_ip = np.array([r["emb"] for r in ip]); mu, sd = E_ip.mean(0), E_ip.std(0) + 1e-6   # 표준화는 IntPhys 2 (학습 data) 기준
    w = train_probe(pairs, mu, sd, a.l2); cv = probe_cv(pairs, mu, sd, a.l2)
    ov = load_db(os.path.join(a.db100, "record/openvid/vjs"), os.path.join(a.db100, "record/openvid/list.csv"),
                 os.path.join(a.db100, "eval/openvid/videophy/videophy_per_video.csv"))
    E_ov = np.array([r["emb"] for r in ov])
    res, meta = {}, {"probe_ip2": {"n_pairs": len(pairs), "l2": a.l2, "scene_cv_pair_acc": cv}, "n_perm": N_PERM}
    for db in dbs:
        rows = ov if db == "openvid" else load_db(os.path.join(a.db100, f"record/{db}/vjs"), os.path.join(a.db100, f"record/{db}/list.csv"),
                                                    os.path.join(a.db100, f"eval/{db}/videophy/videophy_per_video.csv"))
        E = np.array([r["emb"] for r in rows])
        prev = json.load(open(os.path.join(a.db100, f"eval/{db}/proxy_pc_spearman.json"), encoding="utf-8"))
        wm = {r["video"]: r["wmreward"] for r in prev["videos"]}
        cols = {"full_vjs": [r["full_vjs"] for r in rows], "wmreward": [wm[r["video"]] for r in rows],
                "vjs_motion": rank_resid([r["full_vjs"] for r in rows], [[r["frame_diff"] for r in rows]]),
                "vjs_mot_tex": rank_resid([r["full_vjs"] for r in rows], [[r["frame_diff"] for r in rows], [r["png_bpp"] for r in rows]]),
                "probe_ip2": ((E - mu) / sd) @ w,
                "real_dist": real_dist(E, E_ov, loo_self=(db == "openvid"))}
        pc = [r["pc"] for r in rows]
        res[db] = {}
        for k, x in cols.items():
            rho, pt, pv = spearman(list(map(float, x)), pc)
            res[db][k] = {"label": LABEL[k], "n": len(rows), "spearman_rho": rho, "spearman_p": pv, "spearman_p_t": pt,
                          "sig": bool(pv is not None and pv < a.alpha and len(rows) >= MIN_N_SIG)}
        vc = ["video", "pc"] + list(cols)
        _atomic(os.path.join(a.out_dir, db, "vjepa_feat_videos.csv"), lambda f, rows=rows, cols=cols, vc=vc: (
            csv.writer(f).writerow(vc), csv.writer(f).writerows([[r["video"], r["pc"]] + [float(cols[k][i]) for k in cols] for i, r in enumerate(rows)])))
    _atomic(os.path.join(a.out_dir, "vjepa_feat_scores.json"), lambda f: json.dump({"definition": __doc__, "meta": meta, "metrics": res}, f, ensure_ascii=False, indent=1))
    order = list(LABEL); fmt = lambda x: "—" if x is None else f"{x:.3f}"
    md = ["| Proxy | " + " | ".join(f"{DBNAME[d]} ρ (p)" for d in dbs) + " |", "|---|" + "---:|" * len(dbs)]
    for k in order:
        cells = []
        for d in dbs:
            m = res[d][k]; c = f"{fmt(m['spearman_rho'])} ({fmt(m['spearman_p'])})"
            cells.append(f"**{c}**" if m["sig"] else c)
        md.append(f"| {LABEL[k]} | " + " | ".join(cells) + " |")
    md += ["", f"Spearman ρ (proxy 대 VideoPhy PC, 영상 100 개), p = 양쪽 순열 ({N_PERM} 번), 굵게 = p < {a.alpha:g}. "
           f"probe 는 IntPhys 2 짝 {len(pairs)} 개로만 학습 (PC 안 씀), 장면 5-fold 짝 정답률 {cv:.2f}."]
    _atomic(os.path.join(a.out_dir, "vjepa_feat_table.md"), lambda f: f.write("\n".join(md) + "\n"))
    _atomic(os.path.join(a.out_dir, "vjepa_feat_table.csv"), lambda f: (csv.writer(f).writerow(["proxy"] + [f"{d} {c}" for d in dbs for c in ("rho", "p", "sig")]),
            csv.writer(f).writerows([[k] + [res[d][k][c] for d in dbs for c in ("spearman_rho", "spearman_p", "sig")] for k in order])))
    print("\n".join(md), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("run"); s.add_argument("--db100", required=True); s.add_argument("--ip2", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--dbs", default="gen,openvid"); s.add_argument("--l2", type=float, default=1.0); s.add_argument("--alpha", type=float, default=0.05)
    a = ap.parse_args(argv)
    return {"run": cmd_run}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
