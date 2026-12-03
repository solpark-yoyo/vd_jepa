"""V-JEPA proxy 대 VideoPhy PC Spearman 표 (CPU, 매번 다시 계산; 파일은 tmp → rename).

입력 (db100 = topk_vjs_and_wmreward_track_pc_db100 결과, 읽기만):
  <db100>/eval/<db>/proxy_pc_videos.csv  video, pc (VideoPhy PC), full_vjs (ours), wmreward (= −surprise)
  <db100>/record/<db>/vjs/{scores.jsonl (frame_diff·png_bpp), emb/<id>.npy}
  <exp>/record/<db>/vjepa_raw_v1/<id>.npz  (extract; raw 가 필요한 proxy 만)
출력 (<exp> = 이 실험 폴더):
  eval/<db>/proxy_scores.csv   영상별 PC·ours·WMReward·proxy 값
  eval/proxy_pc.json           ρ·순열 p·t 근사 p·n·WMReward 재현 차이
  results/proxy_pc_table.{md,csv}  행 ours (Full VJS) · WMReward · 새 proxy (판 순), 열 OpenVid (실영상) · 생성형 (VideoPhy) ρ ↑ (괄호 = 양쪽 순열 p),
                                   굵게 = p < α 이고 n ≥ 20.

  python -m utils_local.physical_aware.vjepa_proxy.table --db100 <db100> --exp <exp> [--dbs openvid,gen] [--proxies all|k1,k2] [--n_perm 10000]
"""
import argparse
import csv
import json
import os
import sys

import numpy as np

from utils_local.jepa_score.sv_trunc import sv_name
from utils_local.physical_aware.proxy_pc_spearman import MIN_N_SIG, _atomic, _rows, read_vjs_rows, spearman
from utils_local.physical_aware.vjepa_proxy import plugins as PL
from utils_local.physical_aware.vjepa_proxy.extract import RAW_SETS, check_in_workdir, file_sha, raw_ok, raw_path

DBNAME = {"openvid": "OpenVid (실영상)", "gen": "생성형 (VideoPhy)"}
BASE = [("full_vjs", "ours (Full VJS)"), ("wmreward", "WMReward")]


META = {}   # plugin 이 남기는 부가 기록 (예 probe 의 pool CV 정답률) → eval/proxy_pc.json meta.plugins


class Ctx:
    """한 DB 의 영상 목록·입력. PC 는 proxy 에 주지 않음 (self._pc 는 표 계산용)."""
    def __init__(self, db100, exp, db):
        self.db = db
        base = _rows(os.path.join(db100, "eval", db, "proxy_pc_videos.csv"))
        lst = [r["video"] for r in _rows(os.path.join(db100, "record", db, "list.csv"))]
        if sorted(r["video"] for r in base) != sorted(lst) or len(set(lst)) != len(lst):
            raise SystemExit(f"[vjepa_table] {db}: proxy_pc_videos.csv 와 list.csv 의 영상이 다름")
        by = {r["video"]: r for r in base}
        self.videos = lst; self.n = len(lst)
        self.captions = [r.get("caption", "") for r in _rows(os.path.join(db100, "record", db, "list.csv"))]   # gen = prompt, openvid = OpenVid caption
        self._exp = exp; self.meta = META
        self._pc = np.array([_f(by[v]["pc"], v, "pc") for v in lst])
        self._cols = {k: np.array([_f(by[v][k], v, k) for v in lst]) for k in ("full_vjs", "wmreward")}
        vr = read_vjs_rows(os.path.join(db100, "record", db, "vjs"))
        for k in ("frame_diff", "png_bpp"):
            self._cols[k] = np.array([_f(vr.get(v, {}).get(k), v, k) for v in lst])
        self._embdir = os.path.join(db100, "record", db, "vjs", "emb")
        self._db100 = db100
        self._clipdir = os.path.join(db100, "record", db, "clips")
        self._rawroot = os.path.join(exp, "record", db)
        self._raw = {}; self._sha = {}

    def pool_items(self):
        """학습용 OpenVid pool (dev·보류 영상과 겹치지 않음; PC 없음) 의 (video, caption) — record/pool/list.csv."""
        p = os.path.join(self._exp, "record", "pool", "list.csv")
        if not os.path.exists(p):
            raise FileNotFoundError(f"pool 목록 없음: {p} (shell 의 pool 단계를 먼저)")
        items = [(r["video"], r.get("caption", "")) for r in _rows(p)]
        both = {os.path.basename(v) for v, _ in items} & {os.path.basename(v) for v in self.videos}   # 평가 영상이 학습·참조에 들어가면 멈춤 (Codex v3 r2)
        if both:
            raise SystemExit(f"[vjepa_table] pool 과 평가 DB {self.db} 가 겹침 {len(both)} 개: {sorted(both)[:3]}")
        return items

    def pool_raw(self, vid, pert="none"):
        """pool 영상 (섭동 pert) 의 v3 원자료. 원본 영상 내용 (sha256) 이 뽑을 때와 같은지 확인 (Codex v3 r1)."""
        import json
        from utils_local.physical_aware.vjepa_proxy.extract import ROOT, item_id
        d = os.path.join(self._exp, "record", "pool", "vjepa_raw_v3")
        if "pool_root" not in self._sha:
            self._sha["pool_root"] = os.path.join(ROOT, json.load(open(os.path.join(d, "condition.json"), encoding="utf-8"))["pool_root"])
        key = ("pool", vid)
        if key not in self._sha:
            self._sha[key] = file_sha(os.path.join(self._sha["pool_root"], vid))
        p = raw_path(d, item_id(vid, pert))
        if not raw_ok(p, self._sha[key], "v3"):
            raise FileNotFoundError(f"pool 원자료 없음: {p}")
        with np.load(p, allow_pickle=False) as z:
            return {k: z[k] for k in z.files}

    def col(self, k):
        return self._cols[k].copy()

    def emb(self):
        return _embs(self._embdir, self.videos)

    def ref_emb(self):   # OpenVid 참조 분포는 쓰는 proxy 에서만 읽음 (Codex r2)
        reflist = [r["video"] for r in _rows(os.path.join(self._db100, "record", "openvid", "list.csv"))]
        return _embs(os.path.join(self._db100, "record", "openvid", "vjs", "emb"), reflist)

    def raw(self, i, ver="v1"):
        """원자료 판 ver 의 i 번째 영상 npz (지금 clip 과 같은 내용에서 뽑았는지 확인; Codex r2)."""
        if (i, ver) not in self._raw:
            p = raw_path(os.path.join(self._rawroot, f"vjepa_raw_{ver}"), self.videos[i])
            if i not in self._sha:
                self._sha[i] = file_sha(os.path.join(self._clipdir, os.path.basename(self.videos[i])))
            if not raw_ok(p, self._sha[i], ver):
                raise FileNotFoundError(f"원자료 없음·옛 판·clip 이 바뀜: {p} (extract --raw_ver {ver} 를 먼저)")
            with np.load(p, allow_pickle=False) as z:
                self._raw[(i, ver)] = {k: z[k] for k in z.files}
        return self._raw[(i, ver)]


def _f(x, v, k):
    try:
        y = float(x)
    except (TypeError, ValueError):
        raise SystemExit(f"[vjepa_table] {v} 의 {k} 가 없음·숫자 아님: {x!r}")
    if not np.isfinite(y):
        raise SystemExit(f"[vjepa_table] {v} 의 {k} 가 유한하지 않음: {y}")
    return y


def _embs(d, vids):
    out = []
    for v in vids:
        e = np.load(os.path.join(d, sv_name(v))).astype(np.float64)
        if e.ndim != 1 or not np.all(np.isfinite(e)):
            raise SystemExit(f"[vjepa_table] emb 가 잘못됨: {d}/{sv_name(v)}")
        out.append(e)
    return np.array(out)


def pick(spec):
    keys = list(PL.REGISTRY) if spec == "all" else [k for k in spec.split(",") if k]
    bad = [k for k in keys if k not in PL.REGISTRY]
    if bad:
        raise SystemExit(f"[vjepa_table] 모르는 proxy {bad} (있는 것: {list(PL.REGISTRY)})")
    return sorted(keys, key=lambda k: (PL.REGISTRY[k]["round"], list(PL.REGISTRY).index(k)))


def compute(a):
    PL._POOL.clear(); META.clear()   # 실험마다 pool 학습 결과를 새로 (Codex v3 r1)
    keys = pick(a.proxies); dbs = [d for d in a.dbs.split(",") if d]
    for d in dbs:
        if d not in DBNAME:
            raise SystemExit(f"[vjepa_table] --dbs 는 {list(DBNAME)}: {d}")
    res, scores, skipped, repro = {}, {}, {}, {}
    for db in dbs:
        ctx = Ctx(a.db100, a.exp, db)
        cols = {k: ctx.col(k) for k, _ in BASE}
        for k in keys:
            try:
                x = np.asarray(PL.REGISTRY[k]["fn"](ctx), dtype=np.float64)
            except FileNotFoundError as e:
                if a.strict:
                    raise SystemExit(f"[vjepa_table] {db} {k}: {e}")
                skipped.setdefault(db, []).append(k); print(f"[vjepa_table] {db} {k} 건너뜀: {e}", flush=True); continue
            if x.shape != (ctx.n,) or not np.all(np.isfinite(x)):
                raise SystemExit(f"[vjepa_table] {db} {k}: 길이 {ctx.n} 의 유한한 배열이 아님 ({x.shape})")
            cols[k] = x
        try:   # WMReward 재현 확인: 원자료 s1f_c8 의 −max_w = 기록된 wmreward (같은 clip·설정)
            wm = -PL._win(ctx, "s1f_c8")
            repro[db] = float(np.max(np.abs(wm - ctx.col("wmreward"))))
            if repro[db] > a.repro_tol:
                raise SystemExit(f"[vjepa_table] {db}: 원자료로 다시 잰 WMReward 가 기록과 다름 (최대 {repro[db]:.2e} > {a.repro_tol})")
        except FileNotFoundError:
            repro[db] = None
        res[db] = {}
        for k, x in cols.items():
            rho, pt, pp = spearman(list(map(float, x)), list(map(float, ctx._pc)), n_perm=a.n_perm)
            res[db][k] = {"rho": rho, "p_perm": pp, "p_t": pt, "n": ctx.n, "sig": bool(pp is not None and pp < a.alpha and ctx.n >= MIN_N_SIG)}
            if k != "wmreward":
                res[db][k]["vs_wmreward"] = delta_boot(x, cols["wmreward"], ctx._pc, n_boot=a.n_boot)
        scores[db] = (ctx, cols)
    return keys, dbs, res, scores, skipped, repro


def _rho(x, y):
    from scipy import stats
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx = rx - rx.mean(); ry = ry - ry.mean()
    d = np.linalg.norm(rx) * np.linalg.norm(ry)
    return float(rx @ ry / d) if d > 0 else float("nan")


def delta_boot(x, w, pc, n_boot=2000, seed=0):
    """Δρ = ρ(proxy, PC) − ρ(WMReward, PC), 영상 짝 bootstrap (같은 표본을 두 proxy 에 함께) → (Δρ, 95 % CI, 양쪽 p = 2·min(P(Δ*≤0), P(Δ*≥0)))."""
    x, w, pc = map(np.asarray, (x, w, pc)); n = len(pc); rng = np.random.default_rng(seed)
    d0 = _rho(x, pc) - _rho(w, pc); ds = []
    if not np.isfinite(d0):
        return {"delta": None, "ci95": None, "p_boot": None}
    for _ in range(n_boot):
        i = rng.integers(0, n, n); ds.append(_rho(x[i], pc[i]) - _rho(w[i], pc[i]))
    ds = np.array(ds); ds = ds[np.isfinite(ds)]
    p = min(1.0, 2 * min(np.mean(ds <= 0), np.mean(ds >= 0))) if len(ds) else None
    return {"delta": d0, "ci95": [float(np.quantile(ds, .025)), float(np.quantile(ds, .975))] if len(ds) else None, "p_boot": p}


def label(k):
    return dict(BASE).get(k) or PL.REGISTRY[k]["label"]


def write(a, keys, dbs, res, scores, skipped, repro):
    for db in dbs:
        ctx, cols = scores[db]; names = list(cols)
        _atomic(os.path.join(a.exp, "eval", db, "proxy_scores.csv"), lambda f, ctx=ctx, cols=cols, names=names: (
            csv.writer(f).writerow(["video", "pc"] + names),
            csv.writer(f).writerows([[v, float(ctx._pc[i])] + [repr(float(cols[k][i])) for k in names] for i, v in enumerate(ctx.videos)])))
    rows = [k for k, _ in BASE] + [k for k in keys if all(k in res[d] for d in dbs)]
    fmt = lambda x: "—" if x is None else f"{x:.3f}"
    md = ["| Proxy | 판 | " + " | ".join(f"{DBNAME[d]} ρ ↑" for d in dbs) + " |", "|---|---:|" + "---:|" * len(dbs)]
    beat = []
    for k in rows:
        cells = []
        for d in dbs:
            m = res[d][k]; c = f"{fmt(m['rho'])} ({fmt(m['p_perm'])})"
            cells.append(f"**{c}**" if m["sig"] else c)
        rnd = "—" if k in dict(BASE) else str(PL.REGISTRY[k]["round"])
        md.append(f"| {label(k).replace('|', chr(92) + '|')} | {rnd} | " + " | ".join(cells) + " |")
        if k not in dict(BASE) and not PL.REGISTRY[k].get("external") and all(res[d][k]["rho"] is not None and res[d]["wmreward"]["rho"] is not None
                                       and res[d][k]["rho"] > res[d]["wmreward"]["rho"] and res[d][k]["sig"] for d in dbs):
            beat.append(k)
    n_new = len([k for k in rows if k not in dict(BASE) and not PL.REGISTRY[k].get("external")])
    md += ["", f"Spearman ρ (proxy 대 VideoPhy PC, 영상 단위, 같은 값은 평균 순위; 클수록 타당하다고 본 방향). 괄호 = 양쪽 순열 p ({a.n_perm} 번, 동점 보존), "
           f"굵게 = p < {a.alpha:g} 이고 n ≥ {MIN_N_SIG}. n = " + ", ".join(f"{DBNAME[d]} {scores[d][0].n}" for d in dbs) + ".",
           f"새 proxy {n_new} 개를 같은 영상에서 시도함 (여러 번 비교: Bonferroni 기준 p < {a.alpha / max(n_new, 1):.4f}). "
           "WMReward = −surprise (공식 scorer, ViT-L, 같은 4 초 clip). 판 = 몇 번째 시도에서 더한 proxy.",
           ]
    if a.prereg:   # 사전 등록 판정 (보류 영상): Δρ bootstrap p 에 Holm (proxy × DB), 탐색 판정과 따로 (Codex v3 r1)
        PREREG = {"surp_s4_24", "ens_vjs_s4", "voe_surprise"}   # research_log/physical_aware/vjepa_proxy_prereg_261129.md 에 적은 두 개만 (Codex pp r2)
        if set(a.prereg.split(",")) != PREREG or "vjepa_proxy_holdout_db100" not in os.path.realpath(a.db100):
            raise SystemExit(f"[vjepa_table] --prereg 는 보류 DB (vjepa_proxy_holdout_db100) 에서 등록한 {sorted(PREREG)} 로만")
        miss = [(k, d) for k in a.prereg.split(",") for d in dbs if k not in res[d]]
        if miss or len(dbs) != 2:
            raise SystemExit(f"[vjepa_table] 사전 등록 proxy 의 결과가 빠짐 {miss} (두 DB 모두 필요) → Holm 판정 안 함")
        tests = [(k, d, res[d][k]["vs_wmreward"]) for k in a.prereg.split(",") for d in dbs]
        order = sorted(range(len(tests)), key=lambda i: (tests[i][2]["p_boot"] if tests[i][2]["p_boot"] is not None else 1.0))
        holm, stop = {}, False
        for r_, i in enumerate(order):
            p_ = tests[i][2]["p_boot"]; thr = a.alpha / (len(tests) - r_)
            rej = (not stop) and p_ is not None and p_ < thr          # Holm 중단은 p 로만 (Codex v3 r2)
            stop = stop or not rej; holm[i] = (rej and (tests[i][2]["delta"] or 0) > 0, thr)
        md.append("사전 등록 판정 (Δρ = proxy − WMReward, 짝 bootstrap p, Holm α " + f"{a.alpha:g}, 검정 {len(tests)} 개): " + "; ".join(
            f"{label(k)} {DBNAME[d]} Δρ {'—' if t['delta'] is None else format(t['delta'], '+.3f')} p {'—' if t['p_boot'] is None else format(t['p_boot'], '.3f')} → {'우월' if holm[i][0] else '우월 아님'} (기준 {holm[i][1]:.4f})"
            for i, (k, d, t) in enumerate(tests)))
        META["prereg_holm"] = [{"proxy": k, "db": d, **t, "holm_pass": holm[i][0], "threshold": holm[i][1]} for i, (k, d, t) in enumerate(tests)]
    scope = "두 DB 모두" if len(dbs) == 2 else f"{DBNAME[dbs[0]]} 에서"
    if beat:
        md.append(f"{scope} WMReward 보다 ρ 가 크고 유의한 proxy (이 영상들에서 고른 탐색 결과 — 우월 확정은 따로 뗀 영상에서 다시 재야 함): "
                  + "; ".join(label(k) + " (" + ", ".join(f"{DBNAME[d]} Δρ {res[d][k]['vs_wmreward']['delta'] or 0:+.3f} "
                                                          f"[{res[d][k]['vs_wmreward']['ci95'][0]:+.3f}, {res[d][k]['vs_wmreward']['ci95'][1]:+.3f}]"
                                                          for d in dbs) + ")" for k in beat) + f". Δρ 괄호 = 영상 짝 bootstrap 95 % 구간 ({a.n_boot} 번).")
    else:
        md.append(f"{scope} WMReward 보다 ρ 가 크고 유의한 proxy: 없음.")
    if any(skipped.values()):
        md.append("원자료가 아직 없어 뺀 proxy: " + "; ".join(f"{DBNAME[d]} {', '.join(v)}" for d, v in skipped.items()))
    _atomic(os.path.join(a.exp, "results", "proxy_pc_table.md"), lambda f: f.write("\n".join(md) + "\n"))
    _atomic(os.path.join(a.exp, "results", "proxy_pc_table.csv"), lambda f: (
        csv.writer(f).writerow(["proxy", "label", "round"] + [f"{d}_{c}" for d in dbs for c in ("rho", "p_perm", "sig")]),
        csv.writer(f).writerows([[k, label(k), "" if k in dict(BASE) else PL.REGISTRY[k]["round"]]
                                 + [res[d][k][c] for d in dbs for c in ("rho", "p_perm", "sig")] for k in rows])))
    meta = {"plugins": META, "n_perm": a.n_perm, "alpha": a.alpha, "raw_vers": list(RAW_SETS), "wmreward_repro_maxabs": repro, "skipped": skipped,
            "proxies": {k: {kk: v for kk, v in PL.REGISTRY[k].items() if kk != "fn"} for k in keys}, "beat_wmreward": beat, "n_boot": a.n_boot}
    _atomic(os.path.join(a.exp, "eval", "proxy_pc.json"), lambda f: json.dump({"meta": meta, "metrics": res}, f, ensure_ascii=False, indent=1, allow_nan=False))
    print("\n".join(md), flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db100", required=True); ap.add_argument("--exp", required=True)
    ap.add_argument("--dbs", default="openvid,gen"); ap.add_argument("--proxies", default="all")
    ap.add_argument("--prereg", default="", help="사전 등록 proxy (쉼표): Δρ bootstrap Holm 판정 줄을 표에 더함 (보류 영상)")
    ap.add_argument("--n_boot", type=int, default=2000, help="Δρ (proxy − WMReward) 짝 bootstrap 횟수")
    ap.add_argument("--n_perm", type=int, default=10000); ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--repro_tol", type=float, default=2e-3, help="원자료로 다시 잰 WMReward 와 기록의 최대 차 (GPU 비결정성 여유)")
    ap.add_argument("--strict", type=int, default=1, help="1 = 원자료가 없는 proxy 가 있으면 멈춤 (기본; Codex v2 r1), 0 = 빼고 표 아래에 적음")
    a = ap.parse_args(argv)
    check_in_workdir(a.exp)
    if a.n_boot < 1 or a.n_perm < 1:
        raise SystemExit("[vjepa_table] --n_boot·--n_perm 은 1 이상")
    write(a, *compute(a))
    return 0


if __name__ == "__main__":
    sys.exit(main())
