"""물리 위반 짝 정답률 (GEOPHYS Table 1 재현 + ours (VoE)): LikePhys 12 장면 · IntPhys 2 (Main) 4 속성.

  pairs : 공식 짝 (baselines/GeoPhys/data/{likephys,intphys2}_pairs.json) → <out>/<ds>/pairs.csv (pair·group·valid·invalid) + list.csv (영상)
  table : score.py 의 <record>/<ds>/<metric>.csv → <results>/violation_pair_accuracy.{md,csv}, <eval>/pairs_<ds>.csv, record/geophys_stores (공식 config 재생용)

δ = u(위반) − u(정상) (u 클수록 위반). 맞음 = δ > 0, 동점 0.5. 장면·속성마다 정답률, M.Avg = 열 평균 (공식 macro_micro). 
신뢰구간 = bootstrap 1000 회 (seed 0): LikePhys 는 장면 단위 (12 장면 재추출), IntPhys 2 는 짝 단위. AUROC 는 영상 점수 (위반 vs 정상) 의 전체 AUROC (합의 행은 '-').
GEOPHYS (논문 설정): frame 마다 평균 pooling 벡터 하나 (atom mean, raw Gram, prep direct = 공식 기본) → 공식 gram_signals.
  DINOv2 L12 angcons · DINOv3 L18 (LikePhys)/L12 (IntPhys 2) angcons · CORnet-S speedstd (IT / V1) · VOneNet vone_block accel.
  논문은 IntPhys 2 의 backbone 별 신호와 z 정규화 집합을 적지 않음 → 신호는 LikePhys 와 같게, z = δ / RMS(δ) (그 데이터의 모든 짝; 부호를 바꿔도 같은 값 = 라벨을 쓰지 않는 척도).
  Majority = 맞다는 표가 과반 (4 개면 ≥ 3, 논문; 3 개면 ≥ 2), 2–2 동점은 z 합의 부호로 결정 (논문 미기재). OR = argmax |z_b| 의 부호 (논문 정의, 라벨 안 씀).
  'OR (하나라도 맞음, 라벨 사용 상한)' 은 참고 행: 논문 OR 98.3 이 어느 정의인지 가늠용.
GeoPhys 공식 config 재생 (geophys_detection.json) 은 member 들의 부호 투표 (geophys.ensemble.vote_pairs). 점수가 없는 backbone 의 member 는 빠짐 (공식 repo 값 92.2/90.1 은 GeoPhys+).
  (공식 config 는 이 벤치마크들 위에서 고른 member·scale 을 담고 있을 수 있음: held-out 여부 미기재.)
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np

from utils_local.physical_aware.detection_metric.score import GEO, ROOT, geophys, item_name

METRICS_ONLY = []                         # table --metrics: 이 metric 의 점수만 (비우면 모두)
DS = {"likephys": {"root": "datasets/LikePhys/data", "pre": ""}, "intphys2": {"root": "datasets/IntPhys2/Main", "pre": "Videos/"}}
PAPER_MAIN = {"likephys": ["ball_collision", "ball_drop", "block_slide", "cloth_drape", "faucet", "flag", "fluid", "pendulum", "pyramid", "river", "shadow", "shadow_camera"],
              "intphys2": ["continuity", "immutability", "permanence", "solidity"]}
PAPER = [("GEOPHYS DINOv2 †", "100 45 100 92 93 81 60 89 100 61 62 60", 78.6, "62 53 58 61", 58.8), ("GEOPHYS DINOv3 †", "100 38 100 92 97 81 83 87 100 84 65 43", 80.8, "66 58 69 51", 60.5),
         ("GEOPHYS CORnet-S †", "80 83 100 78 89 94 51 86 100 55 57 65", 78.2, "58 65 67 56", 61.1), ("GEOPHYS VOneNet †", "90 82 100 88 19 61 94 90 100 59 87 62", 77.6, "66 58 72 53", 61.7),
         ("GEOPHYS Majority †", "100 77 100 95 99 96 93 96 100 86 83 78", 90.9, "78 75 83 75", 77.5), ("GEOPHYS OR †", "100 88 100 100 100 100 97 99 100 100 97 92", 98.3, "94 91 95 93", 93.3)]
GEO_COL = {"likephys": {"dinov2": "12|direct|angcons", "dinov3": "18|direct|angcons", "cornet": "IT|direct|speedstd", "vonenet": "vone_block|direct|accel"},
           "intphys2": {"dinov2": "12|direct|angcons", "dinov3": "12|direct|angcons", "cornet": "V1|direct|speedstd", "vonenet": "vone_block|direct|accel"}}
GEO_VARIANTS = ((" [flat · hf]", "flat · hf", True), (" [mean · direct]", "mean · direct", False))     # (행 이름 꼬리, 설명, 열 바꾸기)


def geo_col(ds, bb, var):
    c = GEO_COL[ds][bb]
    return c.replace("|direct|", "|hf|") + "|flat" if var else c


GEO_NAME = {"dinov2": "DINOv2", "dinov3": "DINOv3", "cornet": "CORnet-S", "vonenet": "VOneNet"}


def group_name(ds, g):
    return g[:-len("_videos")] if ds == "likephys" and g.endswith("_videos") else g


def paper650(ps):
    """논문 LikePhys 650 짝 (추정) = 공식 800 짝에서 위반 이름이 invalid_ 로 시작하는 15 종 × 10 짝을 뺀 것 (수·장면별 값으로 추정, 논문에 명시는 없음)."""
    out = [p for p in ps if not p["viol"].startswith("invalid_")]
    if len(out) != 650:
        raise SystemExit(f"[violation_pair_accuracy] paper650: {len(out)} 짝")
    return out


def all_pairs(ds):
    pre = DS[ds]["pre"]
    return [{"pair": i, "group": group_name(ds, p["group"]), "valid": pre + p["valid"], "invalid": pre + p["invalid"], "viol": p["viol"], "sub": p["sub"]}
            for i, p in enumerate(json.load(open(os.path.join(GEO, "data", f"{ds}_pairs.json"))))]


def load_pairs(ds, record=None):
    """record 가 있으면 그 실험이 고른 짝 (pairs.csv), 없으면 공식 전체."""
    p = record and os.path.join(record, ds, "pairs.csv")
    if p:
        return [{**r, "pair": int(r["pair"])} for r in csv.DictReader(open(p, newline=""))]
    return all_pairs(ds)


def pick_pairs(ds, n, seed):
    """장면 (LikePhys)·속성 (IntPhys 2) 마다 고르게 n 짝 (나머지 자리는 seed 로 고른 장면). 그 안에서는 층 순서로 늘어놓고 같은 간격으로 뽑음
    (LikePhys = 위반 종류, IntPhys 2 = 난이도·카메라 비율; IntPhys 2 는 장면 (sub) 마다 최대 한 짝 → 같은 장면 변형이 안 섞임)."""
    import random
    ps = all_pairs(ds); rng = random.Random(seed); groups = PAPER_MAIN[ds]
    if n <= 0 or n >= len(ps):
        return ps
    meta = {}
    if ds == "intphys2":
        for r in csv.DictReader(open(os.path.join(ROOT, DS[ds]["root"], "metadata.csv"), newline="")):
            meta["Videos/" + os.path.basename(r["file_name"])] = (r["Difficulty"], r["Camera"])
    extra = rng.sample(groups, n - len(groups) * (n // len(groups)))
    out = []
    for g in groups:
        k = n // len(groups) + (g in extra); c = [p for p in ps if p["group"] == g]; rng.shuffle(c)
        if ds == "intphys2":
            seen, u = set(), []
            for p in c:
                if p["sub"] not in seen:
                    seen.add(p["sub"]); u.append(p)
            c = sorted(u, key=lambda p: meta[p["valid"]])
        else:
            c = sorted(c, key=lambda p: p["viol"])
        if len(c) < k:
            raise SystemExit(f"[violation_pair_accuracy] {ds} {g}: {len(c)} 짝 < {k}")
        off = rng.random(); out += [c[min(len(c) - 1, int((i + off) * len(c) / k))] for i in range(k)]
    return sorted(out, key=lambda p: p["pair"])


def cmd_pairs(a):
    for ds in a.datasets.split(","):
        d = os.path.join(a.record, ds); os.makedirs(d, exist_ok=True); ps = paper650(all_pairs(ds)) if a.lp650 and ds == "likephys" else pick_pairs(ds, a.n, a.seed)
        if len({p["pair"] for p in ps}) != len(ps):
            raise SystemExit("[violation_pair_accuracy] 짝 중복")
        if set(p["group"] for p in ps) != set(PAPER_MAIN[ds]):
            raise SystemExit(f"[violation_pair_accuracy] {ds} 장면이 논문 열과 다름: {sorted(set(p['group'] for p in ps))}")
        with open(os.path.join(d, "pairs.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(ps[0])); w.writeheader(); w.writerows(ps)
        vids = list(dict.fromkeys(v for p in ps for v in (p["valid"], p["invalid"])))
        miss = [v for v in vids if not os.path.isfile(os.path.join(ROOT, DS[ds]["root"], v))]
        if miss:
            raise SystemExit(f"[violation_pair_accuracy] {ds}: 영상 없음 {len(miss)} 개 {miss[:3]}")
        with open(os.path.join(d, "list.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["video"]); w.writerows([[v] for v in vids])
        n_reuse = sum(reuse_items(os.path.join(r, ds), d, vids) for r in a.reuse.split(",") if r)
        print(f"[violation_pair_accuracy] {ds}: {len(ps)} 짝, {len(vids)} 영상, 옛 점수 npz 재사용 {n_reuse}", flush=True)
    return 0


def reuse_items(src, dst, vids):
    """다른 규모 실험 (같은 code·가중치) 에서 이미 계산한 영상별 npz 를 복사. 조건 (condition.json)·영상 sha256 은 score.py 가 다시 확인."""
    import shutil
    n = 0
    for m in sorted(os.listdir(src)) if os.path.isdir(src) else []:
        if not os.path.isfile(os.path.join(src, m, "condition.json")):
            continue
        os.makedirs(os.path.join(dst, m, "items"), exist_ok=True)
        cs, cd = os.path.join(src, m, "condition.json"), os.path.join(dst, m, "condition.json")
        if not os.path.exists(cd):
            shutil.copy(cs, cd)
        elif json.load(open(cs)) != json.load(open(cd)):
            print(f"[violation_pair_accuracy] {m}: 조건이 달라 옛 점수를 쓰지 않음", flush=True); continue
        for v in vids:
            s, t = os.path.join(src, m, "items", item_name(v)), os.path.join(dst, m, "items", item_name(v))
            if os.path.exists(s) and not os.path.exists(t):
                shutil.copy2(s, f"{t}.tmp"); os.replace(f"{t}.tmp", t); n += 1
    return n


def correct(d):
    d = np.asarray(d, np.float64)
    if not np.isfinite(d).all():
        raise SystemExit("[violation_pair_accuracy] δ 에 유한하지 않은 값")
    return np.where(d > 0, 1.0, np.where(d < 0, 0.0, 0.5))


def macro(c, g, groups):
    return float(np.mean([c[g == u].mean() for u in groups if (g == u).any()]))


def boot_ci(c, g, groups, ds, n=1000, seed=0):
    rng = np.random.default_rng(seed); out = []
    per = np.array([c[g == u].mean() for u in groups])
    for _ in range(n):
        if ds == "likephys":
            out.append(per[rng.integers(0, len(per), len(per))].mean())
        else:
            i = rng.integers(0, len(c), len(c)); out.append(macro(c[i], g[i], groups))
    return np.percentile(out, [2.5, 97.5])


def auroc(pos, neg):
    from scipy.stats import rankdata
    r = rankdata(np.r_[pos, neg]); n, m = len(pos), len(neg)
    return float((r[:n].sum() - n * (n + 1) / 2) / (n * m))


def zrms(d):
    return np.asarray(d, np.float64) / (np.sqrt(np.mean(np.square(d))) + 1e-12)


def majority(Z):
    """양수 표·음수 표를 따로 셈: 4 개면 ≥ 3 (논문), 아니면 과반 초과. 어느 쪽도 안 되면 (2–2·0 표) z 합의 부호."""
    n = len(Z); need = 3 if n == 4 else n // 2 + 1
    p, m = (Z > 0).sum(0), (Z < 0).sum(0)
    return np.where(p >= need, 1.0, np.where(m >= need, -1.0, np.sign(Z.sum(0))))


def by_or(Z):
    k = np.abs(Z).argmax(0)
    return Z[k, np.arange(Z.shape[1])]


def any_correct(D):
    return np.stack(D).max(0)                # correct(최댓값) = backbone 별 정답 (동점 0.5) 의 최댓값


def read_scores(record, ds, metric):
    p = os.path.join(record, ds, f"{metric}.csv")
    if not os.path.exists(p) or (METRICS_ONLY and metric not in METRICS_ONLY):
        return None
    rows = list(csv.DictReader(open(p, newline="")))
    out = {c: {r["video"]: float(r[c]) for r in rows} for c in rows[0] if c != "video"}
    bad = [c for c, s in out.items() if not np.isfinite(list(s.values())).all()]
    if bad:
        raise SystemExit(f"[violation_pair_accuracy] {p}: 유한하지 않은 점수 열 {bad[:3]}")
    return out


def official_vote(record, ds, method="geophys"):
    """공식 member 투표를 점수 npz (--tokens 1) 에서 만든 공식 형식 store 위에서 (점수가 있는 backbone 의 member 만)."""
    B, E, S = geophys()
    import geophys.members as M
    from geophys.ensemble import vote_pairs
    cfg = json.load(open(os.path.join(GEO, "configs", f"{method}_detection.json")))
    block = dict(cfg["datasets"][ds]); have = {bb for bb in GEO_NAME if (not METRICS_ONLY or f"geo_{bb}" in METRICS_ONLY) and os.path.isfile(os.path.join(record, ds, f"geo_{bb}.csv"))}; ms = [m for m in block["members"] if m["backbone"] in have]
    pairs = load_pairs(ds, record); root = os.path.join(record, "geophys_stores")
    vids = list(dict.fromkeys(v for p in pairs for v in (p["valid"], p["invalid"]))); vi = {v: i for i, v in enumerate(vids)}
    for bb, prep in sorted({(m["backbone"], m["prep"]) for m in ms}):
        out = os.path.join(root, f"{ds}_{bb}_{prep}")
        layers = sorted({str(m["layer"]) for m in ms if m["backbone"] == bb and m["prep"] == prep})
        its = os.path.join(record, ds, f"geo_{bb}", "items")
        if not os.path.isdir(its):
            return None
        st = [os.stat(os.path.join(its, item_name(v))) for v in vids]          # 입력 (점수 npz·조건·member 설정) 지문이 같을 때만 store 재사용
        key = hashlib.sha256(json.dumps([pairs, vids, layers, [[x.st_size, x.st_mtime_ns] for x in st], open(os.path.join(record, ds, f"geo_{bb}", "condition.json")).read()]).encode()).hexdigest()
        if os.path.exists(os.path.join(out, "meta.json")) and json.load(open(os.path.join(out, "meta.json"))).get("input_key") == key:
            continue
        if os.path.exists(os.path.join(out, "meta.json")):
            os.remove(os.path.join(out, "meta.json"))
        os.makedirs(out, exist_ok=True); atoms = None; G = None; sq = {}; dt = {}; P = None
        for i, v in enumerate(vids):
            with np.load(os.path.join(its, item_name(v))) as z:
                if G is None:
                    atoms = [k.split("|")[3] for k in z.files if k.startswith(f"gram|{layers[0]}|{prep}|")]
                    P = z[f"sq|{layers[0]}|{prep}|raw"].shape[0]; T = 60
                    G = np.zeros((len(vids), len(layers), len(atoms), T, T), np.float32)
                    for var in ("raw", "l2", "spd"):
                        sq[var] = np.zeros((len(vids), len(layers), P, T - 1), np.float32); dt[var] = np.zeros((len(vids), len(layers), P, T - 2), np.float32)
                for li, L in enumerate(layers):
                    for ai, at in enumerate(atoms):
                        g = z[f"gram|{L}|{prep}|{at}"]; G[i, li, ai, :len(g), :len(g)] = g
                    for var in ("raw", "l2", "spd"):
                        s, d = z[f"sq|{L}|{prep}|{var}"], z[f"dot|{L}|{prep}|{var}"]
                        sq[var][i, li, :, :s.shape[1]] = s; dt[var][i, li, :, :d.shape[1]] = d
        np.save(os.path.join(out, "gram.npy"), G)
        for var in ("raw", "l2", "spd"):
            np.save(os.path.join(out, f"t2_{var}_sq.npy"), sq[var]); np.save(os.path.join(out, f"t2_{var}_dot.npy"), dt[var])
        meta = {"videos": vids, "layers": layers, "atoms": atoms, "P": int(P), "input_key": key,
                "pairs": [{"group": p["group"], "sub": p["sub"], "viol": p["viol"], "vi": vi[p["valid"]], "ii": vi[p["invalid"]]} for p in pairs]}
        t = os.path.join(out, "meta.json.tmp"); json.dump(meta, open(t, "w")); os.replace(t, os.path.join(out, "meta.json"))
    block["members"] = ms
    deltas, group = M.detection_members({"datasets": {ds: block}}, ds, root, progress=False)
    nan = int(sum(np.isnan(d).any() for d in deltas))                          # 공식은 NaN (짧은 영상의 빈 구간) 을 0 으로 두고 투표 → 그대로 두고 수만 적음
    cells = len({f"{m['signal']}|{m['backbone']}" for m in ms})
    return np.where(vote_pairs(deltas, ms) > 0, 1.0, -1.0), len(ms), cells, nan, len(have)


def cmd_table(a):
    rows, missing, notes, perpair = {}, [], [], {}
    metas = {ds: load_pairs(ds, a.record) for ds in a.datasets.split(",")}
    order = []
    def put(name, ds, d, g, u=None):
        if name not in rows:
            rows[name] = {}; order.append(name)
        c = correct(d); groups = PAPER_MAIN[ds]
        rows[name][ds] = ([100 * c[g == x].mean() for x in groups], 100 * macro(c, g, groups), 100 * boot_ci(c, g, groups, ds, a.n_boot), u and 100 * auroc(*u))
        perpair.setdefault(ds, {})[name] = c
    for ds in a.datasets.split(","):
        ps = metas[ds]; g = np.array([p["group"] for p in ps])
        def delta(s):
            return np.array([s[p["invalid"]] - s[p["valid"]] for p in ps])
        def uu(s):
            return ([s[v] for v in dict.fromkeys(p["invalid"] for p in ps)], [s[v] for v in dict.fromkeys(p["valid"] for p in ps)])
        Zs = {}
        for tail, desc, var in GEO_VARIANTS:
            D = {}
            for bb in ("dinov2", "dinov3", "cornet", "vonenet"):
                s = read_scores(a.record, ds, f"geo_{bb}")
                if s is None:
                    if var:
                        missing.append(f"{ds}: geo_{bb}")
                    continue
                col = s.get(geo_col(ds, bb, var))
                if col is None:
                    missing.append(f"{ds}: geo_{bb} {desc}"); continue
                D[bb] = delta(col); put(f"GEOPHYS {GEO_NAME[bb]}{tail}", ds, D[bb], g, uu(col))
            if D:
                n = len(D); Z = Zs[tail] = np.stack([zrms(d) for d in D.values()])
                put(f"GEOPHYS Majority ({n} backbone){tail}", ds, majority(Z), g); put(f"GEOPHYS OR ({n} backbone, argmax abs z){tail}", ds, by_or(Z), g)
                put(f"GEOPHYS OR ({n} backbone, 하나라도 맞음 · 라벨 사용 상한){tail}", ds, any_correct(list(D.values())), g)
        D = bool(Zs)
        ov = official_vote(a.record, ds) if D and a.official else None
        if ov:
            put(f"GEOPHYS 공식 config 투표 ({'4 backbone' if ov[4] == 4 else str(ov[4]) + ' backbone 의 member 만'})", ds, ov[0], g); notes.append(f"{ds} 공식 config 투표: member {ov[1]} 개 · 신호–backbone cell {ov[2]} 개, NaN 이 있는 member {ov[3]} 개 (공식처럼 0)")
        for m, nm in (("videomae", "VideoMAE recon error"), ("wm_vitg", "WMReward (ViT-g, 공식)"), ("wm_vitl", "WMReward (ViT-L)")):
            s = read_scores(a.record, ds, m)
            if s is None:
                missing.append(f"{ds}: {m}"); continue
            put(nm, ds, delta(s["score"]), g, uu(s["score"]))
        v = read_scores(a.record, ds, "voe")
        if v is None:
            missing.append(f"{ds}: voe")
        else:
            for c in ("s4", "s8", "s12"):
                put(f"VoE {c}", ds, delta(v[c]), g, uu(v[c]))
            put("ours (VoE)", ds, delta(v["voe_mean"]), g, uu(v["voe_mean"]))
            for tail, Zt in Zs.items():
                Z2 = np.vstack([Zt, zrms(delta(v["voe_mean"]))])
                put(f"GEOPHYS + VoE Majority{tail}", ds, majority(Z2), g); put(f"GEOPHYS + VoE OR{tail}", ds, by_or(Z2), g)
    if not rows:
        raise SystemExit("[violation_pair_accuracy] 점수 csv 가 하나도 없음")
    os.makedirs(a.results, exist_ok=True); os.makedirs(a.eval, exist_ok=True)
    dss = a.datasets.split(",")
    hdr = ["Method"] + [x for ds in dss for x in (*PAPER_MAIN[ds], f"{ds} M.Avg", f"{ds} 95% CI", f"{ds} AUROC")]
    md = ["| " + " | ".join(h if h in ("Method",) or h.endswith("CI") else h + " ↑" for h in hdr) + " |", "|---" * len(hdr) + "|"]; out = []
    for n in order:
        r = [n]
        for ds in dss:
            x = rows[n].get(ds)
            r += (["-"] * (len(PAPER_MAIN[ds]) + 3)) if x is None else [f"{y:.1f}" for y in x[0]] + [f"{x[1]:.1f}", f"[{x[2][0]:.1f}, {x[2][1]:.1f}]", "-" if x[3] is None else f"{x[3]:.1f}"]
        md.append("| " + " | ".join(r) + " |"); out.append(r)
    for n, l, lm, i, im in PAPER:
        pv = {"likephys": (l, lm), "intphys2": (i, im)}
        r = [n] + sum((pv[ds][0].split() + [str(pv[ds][1]), "-", "-"] for ds in dss), [])
        md.append("| " + " | ".join(r) + " |"); out.append(r)
    verdict = []
    for ds, ref in (("likephys", 98.3), ("intphys2", 93.3)):
        for k in [n for n in order if n.startswith("GEOPHYS OR") and "argmax" in n and ds in rows[n]] if ds in dss else []:
            lo, hi = rows[k][ds][2]
            head = f"{ds}: {k} {rows[k][ds][1]:.1f} [{lo:.1f}, {hi:.1f}], 논문 OR {ref}"
            if "(4 backbone" not in k:
                verdict.append(head + " — 재현 판정 보류 (4 backbone 이 아니라 논문과 같은 조건이 아님)")
            else:
                verdict.append(head + f" 은 CI {'안' if lo <= ref <= hi else '밖'} (참고 수치 비교 — 짝 목록·집계가 논문과 달라 재현 여부 판정은 아님)")
    txt = "# 물리 위반 짝 정답률 (%)\n\n" + "\n".join(md) + "\n\n" + "\n".join(f"- {x}" for x in verdict + notes + ([f"빠진 점수: {', '.join(missing)}"] if missing else [])
          + ["주 행 [flat · hf] = patch token 을 이어 붙인 벡터 + hf 전처리, 보조 행 [mean · direct] = 논문 글대로 평균 pooling + 공식 기본 전처리. flat · hf 는 DINOv2 LikePhys 가 논문 장면별 값과 맞는 것을 보고 고른 설정 (사후 선택).", "† = 논문 (arXiv 2606.20707 Table 1) 인용값 (우리 실행 아님). M.Avg 는 열 평균 (논문 M.Avg 는 단순 열 평균과 조금 다름: 정의 미기재).",
             ", ".join(f"{ds}: n={len(metas[ds])} 짝 (열마다 " + "·".join(str(sum(p["group"] == u for p in metas[ds])) for u in PAPER_MAIN[ds]) + ")" for ds in dss) + " — 장면·속성마다 n 이 작아 CI 가 넓음. 공식 전체는 LikePhys 800 짝 (논문 650 = invalid_ 로 시작하는 위반을 뺀 것으로 추정), IntPhys 2 Main 506 짝. CI 는 bootstrap %d 회 (LikePhys 장면 단위, IntPhys 2 짝 단위)." % a.n_boot,
             "공식 config 투표의 member·scale 은 같은 벤치마크를 보고 골랐을 수 있음 (held-out 여부는 공식 문서에 없음)."]) + "\n"
    t = os.path.join(a.results, "violation_pair_accuracy.md.tmp"); open(t, "w").write(txt); os.replace(t, t[:-4])
    with open(os.path.join(a.results, "violation_pair_accuracy.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(hdr); w.writerows(out)
    for ds, d in perpair.items():
        ps = metas[ds]
        with open(os.path.join(a.eval, f"pairs_{ds}.csv"), "w", newline="") as f:
            w = csv.writer(f); w.writerow(["pair", "group", "valid", "invalid", *d])
            for i, p in enumerate(ps):
                w.writerow([p["pair"], p["group"], p["valid"], p["invalid"], *[f"{x[i]:g}" for x in d.values()]])
    print(txt); return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("pairs", "table")); ap.add_argument("--record", required=True)
    ap.add_argument("--results", default=""); ap.add_argument("--eval", default=""); ap.add_argument("--datasets", default="likephys,intphys2")
    ap.add_argument("--n", type=int, default=0, help="pairs: 데이터셋마다 짝 수 (0 = 전체)"); ap.add_argument("--seed", type=int, default=0); ap.add_argument("--reuse", default="", help="pairs: 이미 채점한 다른 규모의 record 폴더 (쉼표로 여럿)"); ap.add_argument("--lp650", type=int, default=0, help="1 = LikePhys 를 논문 650 짝으로 (IntPhys 2 는 --n)")
    ap.add_argument("--metrics", default="", help="table: 이 metric 만 (쉼표)"); ap.add_argument("--n_boot", type=int, default=1000); ap.add_argument("--official", type=int, default=1); ap.add_argument("--any_path", action="store_true", help=argparse.SUPPRESS)   # 시험 전용
    a = ap.parse_args(argv)
    METRICS_ONLY[:] = [m for m in a.metrics.split(",") if m]
    for p in (a.record, a.results, a.eval):
        if p and not a.any_path and not os.path.realpath(p).startswith(os.path.join(os.path.realpath(ROOT), "workdir") + os.sep):
            raise SystemExit(f"[violation_pair_accuracy] 결과는 {ROOT}/workdir 안: {p}")
    return cmd_pairs(a) if a.cmd == "pairs" else cmd_table(a)


if __name__ == "__main__":
    sys.exit(main())
