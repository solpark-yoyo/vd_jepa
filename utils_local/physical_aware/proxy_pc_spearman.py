"""proxy 대 VideoPhy PC Spearman 표 (GT [보조 실험] Full VJS vs PC correlation, 노션 261201 "2. Todo list"; 2026-11-25).

행 (proxy) = Full VJS · Top-1·2·4·8·16 (근사 top-k VJS) · WMReward, 열 = DB (생성형 video DB · OpenVid · IntPhys 2), 값 = 영상 n 개에서
proxy 와 VideoPhy PC 의 Spearman ρ (같은 값은 평균 순위). 양쪽 순열 p (10000 번) < alpha (기본 0.05) 이고 n ≥ 20 인 칸에 표시.

  python -m utils_local.physical_aware.proxy_pc_spearman genlist --gen_list <gen>/list.csv --seed 0 --n 100 --out <record>/gen/list.csv
  python -m utils_local.physical_aware.proxy_pc_spearman cands --list <list.csv> --out <record>/wmreward/candidates.csv
  python -m utils_local.physical_aware.proxy_pc_spearman table --name <db> --list <list.csv> --scores_dir <measure out> \\
         --videophy <videophy_per_video.csv> --wmreward <scores.jsonl> --ks 1,2,4,8,16 --out_dir <eval>/<db> [--alpha 0.05]
  python -m utils_local.physical_aware.proxy_pc_spearman merge --db <이름>=<…/proxy_pc_spearman.json> … --out_dir <results> [--alpha 0.05]

proxy 정의 (값이 클수록 물리적으로 타당하다고 보는 방향):
  full_vjs  = measure scores.jsonl 의 score = Σ_i log max(σ_i, 1e-6) (모든 singular value; sgv_order 와 같음)
  top{k}    = Σ_{i≤k} log max(σ_i, 1e-6), sv/<id>.npy 를 내림차순 (공유 함수 jepa_score.sv_trunc.truncated_vjs; leading sgv 실험과 같은 계산)
  wmreward  = −surprise (wmreward_bon score 의 surprise; WMReward 는 surprise 가 낮은 것을 고름 → reward = −surprise)
genlist: 생성형 video DB (prompt 100 × seed 1) 목록. 영상 경로는 생성 기록 폴더 (list.csv 가 있는 곳) 기준 그대로 → measure·clip 의 --data_root = 그 폴더.
cands: WMReward scorer 입력 표 (wmreward_bon score 의 열). 영상 하나 = 후보 하나 (prompt_id = 파일 이름 stem, seed 0), cand_video = 파일 이름
  (scorer 의 --cand_root = VideoPhy 가 본 것과 같은 VJS 구간 영상 폴더 clips/).
table: 목록의 모든 영상에 full VJS·sv·PC·WMReward 가 있어야 표를 씀 (하나라도 빠지면 옛 표를 지우고 exit 3 → 앞 단계를 같은 명령으로 이어서).
  출력 (tmp → rename): proxy_pc_spearman.csv (proxy, n, spearman_rho, spearman_p, sig), .json (같은 값 + 영상별 값), proxy_pc_videos.csv.
merge: DB 표 json 을 모아 한 표 (proxy_pc_spearman_table.csv·.md). 없는 DB 는 '—' (아직 안 돈 DB 를 빼지 않고 보이게). 매번 다시 (CPU).
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats
from tqdm import tqdm

from utils_local.jepa_score.sv_trunc import EPS, check_sv_names, full_vjs, truncated_vjs
from utils_local.physical_aware.sgv_order import sv_file

CAND_COLS = ["prompt_id", "slot_seed", "cand_k", "cand_seed", "cand_video", "prompt"]   # wmreward_bon score 가 읽는 열 (b21_corr 와 같음)
LABEL = {"full_vjs": "Full VJS", "wmreward": "WMReward"}
N_PERM = 10000   # 순열 검정 횟수 (유의 표시는 순열 p 로)
MIN_N_SIG = 20   # 이보다 작은 표본은 유의 표시 안 함 (t 근사 p)
OUT_FILES = ("proxy_pc_spearman.csv", "proxy_pc_spearman.json", "proxy_pc_videos.csv")


def _atomic(path, write):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        write(f)
    os.replace(tmp, path)


def _rows(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _fin(x):
    return x is not None and isinstance(x, (int, float)) and math.isfinite(x)


def label(name):
    return LABEL.get(name, f"Top-{name[3:]}" if name.startswith("top") else name)


# ---------------------------------------------------------------- cands
def cmd_cands(a):
    rows = _rows(a.list)
    if not rows:
        raise SystemExit(f"[proxy_pc] {a.list} 가 비었음")
    out = [[os.path.splitext(os.path.basename(r["video"]))[0], 0, 0, 0, os.path.basename(r["video"]), r.get("caption", "")] for r in rows]
    if len({o[4] for o in out}) != len(out):
        raise SystemExit("[proxy_pc] 목록에 파일 이름이 같은 영상이 있음 (clips/ 에서 겹침)")
    _atomic(a.out, lambda f: (csv.writer(f).writerow(CAND_COLS), csv.writer(f).writerows(out)))
    print(f"[proxy_pc] WMReward 후보 표 {len(out)} 개 → {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- genlist
def cmd_genlist(a):
    """생성형 video DB 목록: 생성 기록 list.csv (video, prompt_id, seed, prompt) 의 seed 하나 (--seed) 영상을 prompt 마다 하나씩 → video, caption, label, prompt_id."""
    if a.n < 1:
        raise SystemExit("[proxy_pc] --n 은 1 이상")
    rows = [r for r in _rows(a.gen_list) if int(r["seed"]) == a.seed]
    seen, out = set(), []
    for r in rows:
        if r["prompt_id"] in seen:
            raise SystemExit(f"[proxy_pc] prompt {r['prompt_id']} 에 seed {a.seed} 영상이 둘 이상")
        seen.add(r["prompt_id"]); out.append([r["video"], r["prompt"].strip(), "", r["prompt_id"]])
    if len(out) < a.n:
        raise SystemExit(f"[proxy_pc] seed {a.seed} 영상이 {len(out)} 개 (< {a.n}) → 생성이 끝난 뒤 다시")
    out = out[: a.n]
    miss = [o[0] for o in out if not os.path.isfile(os.path.join(os.path.dirname(os.path.abspath(a.gen_list)), o[0]))]
    if miss:
        raise SystemExit(f"[proxy_pc] 목록의 영상 파일 없음 {len(miss)} 개: {miss[:3]}")
    _atomic(a.out, lambda f: (csv.writer(f).writerow(["video", "caption", "label", "prompt_id"]), csv.writer(f).writerows(out)))
    print(f"[proxy_pc] 생성형 DB {len(out)} 영상 (prompt 마다 seed {a.seed}) → {a.out}", flush=True)
    return 0


# ---------------------------------------------------------------- table
def read_vjs_rows(d):
    """measure 의 scores.jsonl (shard 조각 scores_s*of*.jsonl 이 남아 있으면 그것도) 에서 영상마다 마지막 기록 (본 파일 → 조각 순).
    마지막 기록의 score 가 유한하지 않으면 그 영상은 빠짐 (옛 성공 값을 쓰지 않음). 두 파일의 유한 점수가 서로 다르면 멈춤 (Codex twop r1·r2)."""
    out, src = {}, {}
    if not os.path.isdir(d):
        return out
    files = (["scores.jsonl"] if os.path.exists(os.path.join(d, "scores.jsonl")) else []) + sorted(
        f for f in os.listdir(d) if f.startswith("scores_s") and f.endswith(".jsonl"))
    for fn in files:
        last = {}
        for line in open(os.path.join(d, fn), encoding="utf-8"):
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if "id" in r:
                last[r["id"]] = r
        for k, r in last.items():
            ok = isinstance(r.get("score"), (int, float)) and math.isfinite(r["score"])
            if k in out and ok and out[k] is not None and not math.isclose(out[k]["score"], r["score"], rel_tol=1e-6, abs_tol=1e-6):
                raise SystemExit(f"[proxy_pc] {k}: {src[k]} 와 {fn} 의 VJS 가 다름 ({out[k]['score']} · {r['score']}) → 섞지 않음")
            out[k], src[k] = (r if ok else None), fn   # 뒤 파일의 마지막 기록이 이김 (실패 기록이면 그 영상은 빠짐; Codex twop r4)
    return {k: r for k, r in out.items() if r is not None}


def read_pc(path):
    pc, seen = {}, set()
    for r in _rows(path):
        b = os.path.basename(r.get("video", ""))
        if b in seen:
            raise SystemExit(f"[proxy_pc] {path} 에 파일 이름이 같은 영상이 두 번 있음: {b} (Codex r3)")
        seen.add(b)
        try:
            v = float(r["pc"])
        except (KeyError, TypeError, ValueError):
            continue
        if math.isfinite(v):
            pc[b] = v
    return pc


def read_wm(path):
    """wmreward_bon score 의 scores.jsonl → {파일 이름: surprise}. 끊긴 줄·유한하지 않은 값은 무시 (scorer 가 그 영상을 다시 잼). 같은 영상이 두 번이면 뒤 값."""
    out, full = {}, {}
    if not os.path.exists(path):
        return out
    for line in open(path, encoding="utf-8"):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        b = os.path.basename(r["cand_video"])
        if full.setdefault(b, r["cand_video"]) != r["cand_video"]:   # 서로 다른 경로가 같은 이름이면 멈춤 (Codex r5)
            raise SystemExit(f"[proxy_pc] {path}: 파일 이름이 같은 다른 후보 {full[b]!r} · {r['cand_video']!r}")
        s = r.get("surprise")   # 같은 영상의 마지막 기록 기준: 마지막이 유한하지 않으면 그 영상은 빠짐 (옛 값을 쓰지 않음; Codex r4)
        out[os.path.basename(r["cand_video"])] = float(s) if isinstance(s, (int, float)) and math.isfinite(s) else None
    return {k: v for k, v in out.items() if v is not None}


def spearman(x, y, n_perm=N_PERM, seed=0, clusters=None, within=None):
    """같은 값은 평균 순위. 한쪽이 모두 같은 값이면 ρ 정의 불가 (None). 반환 (ρ, t 근사 p, 순열 p).
    순열 p (Codex tqdm r1: 동점이 많은 PC 에서 t 근사가 부정확) = y 의 평균 순위를 seed 고정으로 n_perm 번 섞어 |ρ*| ≥ |ρ| 비율 (양쪽, +1 보정; Phipson & Smyth 2010)."""
    if len(set(x)) < 2 or len(set(y)) < 2:
        return None, None, None
    r = stats.spearmanr(x, y)
    f = lambda v: float(v) if _fin(float(v)) else None
    rx = stats.rankdata(x); ry = stats.rankdata(y)
    rx = (rx - rx.mean()) / np.linalg.norm(rx - rx.mean()); ry = ry - ry.mean(); ry = ry / np.linalg.norm(ry)
    rho = float(rx @ ry)
    rng = np.random.default_rng(seed)
    if clusters is None:
        perm = np.stack([rng.permutation(ry) for _ in range(n_perm)])
    else:
        # 장면 단위 (cluster) 순열 (2026-11-27, IntPhys 2 짝: 같은 장면의 Possible·Impossible 은 독립이 아님): 장면 묶음째 PC 순위를 다른 장면으로 옮기고
        #   묶음 안 자리는 within (IntPhys 2 = Possible·Impossible label) 순으로 고정 → 조건끼리만 옮겨짐 (귀무: 장면과 PC 가 무관, 조건 구조는 유지;
        #   Codex ip2 r1). 모든 장면의 영상 수가 같아야 함 (짝 = 2).
        groups = {}
        for i, c in enumerate(clusters):
            groups.setdefault(c, []).append(i)
        key = (lambda i: (within[i], i)) if within is not None else (lambda i: i)
        blocks = np.array([sorted(g, key=key) for g in groups.values()])
        if within is not None and (len({tuple(sorted(within[i] for i in g)) for g in groups.values()}) != 1
                                   or any(not within[i] for i in range(len(within)))
                                   or any(len({within[i] for i in g}) != len(g) for g in groups.values())):
            raise ValueError("장면마다 조건 (label) 이 비지 않고 서로 다르며 구성이 같아야 조건 자리를 지키는 장면 순열을 함")   # Codex twop r1·r2
        if blocks.dtype == object or blocks.ndim != 2:
            raise ValueError("장면마다 영상 수가 같아야 장면 단위 순열을 함")
        C, m = blocks.shape
        perm = np.empty((n_perm, len(ry)))
        for t in range(n_perm):
            src = blocks[rng.permutation(C)]
            perm[t, blocks.ravel()] = ry[src.ravel()]
    null = perm @ rx
    mu = float(null.mean()) if clusters is not None else 0.0   # 조건을 고정한 장면 순열은 귀무 분포 중심이 0 이 아닐 수 있음 → 중심에서 잰 양쪽 (Codex twop r1)
    p_perm = (1 + int(np.sum(np.abs(null - mu) >= abs(rho - mu) - 1e-12))) / (n_perm + 1)
    return f(r.statistic), f(r.pvalue), float(p_perm)


def _member(vals, k, top):
    """상위 (top) 또는 하위 k 개의 소속 가중치. 경계에 걸친 동점 묶음은 남은 자리 / 묶음 크기 를 똑같이 나눠 가짐 (이름 순 끊기 없음; Codex overlap r1)."""
    w = np.zeros(len(vals)); vals = np.asarray(vals, dtype=np.float64)
    order = sorted(set(vals.tolist()), reverse=top); left = k
    for v in order:
        idx = np.flatnonzero(vals == v)
        take = min(left, len(idx)); w[idx] = take / len(idx); left -= take
        if left <= 0:
            break
    return w


def overlap(rows, name, frac=0.1):
    """필터링 비교 (사용자 11-24 정함): proxy 기준 상위·하위 frac 영상과 PC 기준 상위·하위 frac 영상의 겹침 수.
    k = round(frac·n) (≥ 1). 경계 동점은 소속을 나눠 가져 겹침이 소수일 수 있음 (동점이 없으면 정수). 우연 기대 = k² / n (n 100, k 10 이면 1)."""
    n = len(rows); k = max(1, int(round(frac * n)))
    a = [r[name] for r in rows]; p = [r["pc"] for r in rows]
    top, bot, ptop, pbot = _member(a, k, True), _member(a, k, False), _member(p, k, True), _member(p, k, False)
    f = lambda x: round(float(x), 3)
    return {"k": k, "top_pc_top": f(top @ ptop), "bot_pc_bot": f(bot @ pbot), "opposite": f(top @ pbot + bot @ ptop), "chance": round(k * k / n, 3)}


def cmd_table(a):
    ks = sorted({int(x) for x in a.ks.split(",") if x.strip()})
    if not ks or ks[0] < 1:
        raise SystemExit(f"[proxy_pc] --ks 는 1 이상 정수 (지금 {ks})")
    if not 0 < a.alpha < 1:
        raise SystemExit("[proxy_pc] --alpha 는 0 과 1 사이")
    for fn in OUT_FILES:   # 실패한 다시 돌림 뒤에 옛 표를 새 표로 오인하지 않게 (매번 다시 만드는 CPU 표)
        p = os.path.join(a.out_dir, fn)
        if os.path.exists(p):
            os.remove(p)
    lrows = _rows(a.list)
    vids = [r["video"] for r in lrows]
    scenes = [r["scene"] for r in lrows if r.get("scene")]
    clustered = len(set(scenes)) != len(scenes)
    if a.cluster_scene and not clustered:   # 장면 단위 검정을 요청했는데 scene 이 없거나 모두 다르면 (IntPhys 2 짝 목록이 아님) 멈춤 (Codex twop r4)
        raise SystemExit("[proxy_pc] --cluster_scene 1 인데 목록에 겹치는 scene 이 없음 → 짝 목록이 아님")
    if clustered and not a.cluster_scene:   # 같은 장면 (IntPhys 2 짝 목록) 은 독립 표본이 아님 → 영상 단위 순열 p 가 틀림 (Codex r4)
        raise SystemExit("[proxy_pc] 목록에 같은 scene 의 영상이 여럿 → --cluster_scene 1 (장면 단위 순열 p) 로만 표를 씀")
    if clustered and len(scenes) != len(lrows):
        raise SystemExit("[proxy_pc] scene 열이 빈 영상이 있음 → 장면 단위 순열을 못 함")
    scene_of = {r["video"]: r["scene"] for r in lrows} if clustered else None
    label_of = {r["video"]: r.get("label", "").split("_")[-1] for r in lrows}   # 1_Possible → Possible (짝 안 자리 = 조건)
    try:
        check_sv_names(vids)   # 서로 다른 영상이 같은 sv 파일 이름 ('/'→'__') 이면 멈춤 (공유 규칙, leading sgv 와 같음)
    except ValueError as e:
        raise SystemExit(f"[proxy_pc] {e} → 표를 쓰지 않음")
    if not vids:
        raise SystemExit(f"[proxy_pc] {a.list} 가 비었음")
    if len(set(vids)) != len(vids):
        raise SystemExit("[proxy_pc] 목록에 같은 영상이 두 번 있음 → 표본 수가 줄어 표를 쓰지 않음 (Codex r2)")
    if a.n and len(vids) != a.n:
        raise SystemExit(f"[proxy_pc] 목록 영상 {len(vids)} 개 ≠ --n {a.n}")
    base = [os.path.basename(v) for v in vids]   # PC·WMReward 는 파일 이름으로 잇므로 이름이 겹치면 다른 영상 값이 섞임 (Codex r1)
    if len(set(base)) != len(base):
        raise SystemExit(f"[proxy_pc] 목록에 파일 이름이 같은 영상이 있음 → PC·WMReward 를 잇지 못함")
    vr = read_vjs_rows(a.scores_dir); sc = {k: float(r["score"]) for k, r in vr.items()}
    pc = read_pc(a.videophy) if os.path.exists(a.videophy) else {}
    wm = read_wm(a.wmreward)
    rows, miss, bad = [], [], []
    for v in tqdm(vids, desc=f"[proxy_pc] {a.name} 표", unit="영상", mininterval=5):   # 진행 표시 (사용자 규칙 2026-11-27: tqdm)
        b = os.path.basename(v); f = sv_file(a.scores_dir, v)
        lack = [n for n, ok in (("vjs", v in sc), ("sv", os.path.exists(f)), ("pc", b in pc), ("wmreward", b in wm)) if not ok]
        if lack:
            miss.append(f"{v} ({','.join(lack)})"); continue
        sv = np.load(f)
        if sv.ndim != 1 or len(sv) < ks[-1] or not np.all(np.isfinite(sv)) or np.any(sv < 0) or not 0.0 <= pc[b] <= 1.0:
            bad.append(f"{v} (sv {sv.shape}, PC {pc[b]})"); continue
        if not math.isclose(full_vjs(sv), sc[v], rel_tol=1e-4, abs_tol=1e-3):   # score 와 sv 가 같은 측정·같은 eps 인지 (Codex r3)
            bad.append(f"{v} (score {sc[v]:.4f} ≠ Σlog sv {full_vjs(sv):.4f})"); continue
        r0 = vr[v]   # 합이 같아도 spectrum 이 다를 수 있음 → measure 기록의 가장 큰·작은 singular value 와도 대조 (Codex twop r1)
        if any(isinstance(r0.get(kk), (int, float)) and not math.isclose(float(f_(sv)), r0[kk], rel_tol=1e-4, abs_tol=1e-6)
               for kk, f_ in (("sv_max", np.max), ("sv_min", np.min))):
            bad.append(f"{v} (sv_max·sv_min 이 measure 기록과 다름)"); continue
        rows.append({"video": v, "pc": pc[b], "full_vjs": sc[v], **{f"top{k}": truncated_vjs(sv, k) for k in ks}, "wmreward": -wm[b], "surprise": wm[b]})
    if bad:
        print(f"[proxy_pc] {a.name}: 값이 잘못된 영상 {len(bad)} 개 {bad[:2]} … (sv 1 차원·길이 ≥ {ks[-1]}·유한·0 이상, PC 0–1) → 표를 쓰지 않음", flush=True)
        return 2
    if miss:
        print(f"[proxy_pc] {a.name}: 값이 빠진 영상 {len(miss)} 개 {miss[:3]} … → 표를 쓰지 않음 (앞 단계를 같은 명령으로 이어서)", flush=True)
        return 3
    p = [r["pc"] for r in rows]
    proxies = ["full_vjs", "wmreward"] + [f"top{k}" for k in ks]   # 행 순서 (사용자 2026-11-29): Full VJS, WMReward, Top-1·2·4·8·16
    res = {}
    for n in proxies:
        rho, pt, pv = spearman([r[n] for r in rows], p)
        # IntPhys 2 짝 (2026-11-27 coordinator 정함): 영상 단위 순열 p (위) 와 장면 단위 순열 p 를 둘 다 싣고, 유의 표시는 둘 다 < alpha 일 때만
        ps = spearman([r[n] for r in rows], p, clusters=[scene_of[r["video"]] for r in rows],
                      within=[label_of[r["video"]] for r in rows])[2] if clustered else None
        # 유의 표시 = 순열 p < alpha (동점 보존) 이고 n ≥ MIN_N_SIG; t 근사 p 는 참고로 남김 (Codex r5·tqdm r1)
        res[n] = {"label": label(n), "n": len(rows), "spearman_rho": rho, "spearman_p": pv, "p_method": f"permutation n_perm={N_PERM} seed=0" + (" cluster=scene" if clustered else ""),
                  "spearman_p_t": pt, "spearman_p_scene": ps,
                  "sig": bool(pv is not None and pv < a.alpha and len(rows) >= MIN_N_SIG and (ps is None or ps < a.alpha)), **overlap(rows, n)}
    cols = ["proxy", "label", "n", "spearman_rho", "spearman_p", "spearman_p_scene", "spearman_p_t", "sig", "k", "top_pc_top", "bot_pc_bot", "opposite", "chance"]
    _atomic(os.path.join(a.out_dir, "proxy_pc_spearman.csv"),
            lambda f: (csv.writer(f).writerow(cols), csv.writer(f).writerows([[n] + [v[c] for c in cols[1:]] for n, v in res.items()])))
    vc = list(rows[0])
    _atomic(os.path.join(a.out_dir, "proxy_pc_videos.csv"), lambda f: (csv.writer(f).writerow(vc), csv.writer(f).writerows([[r[c] for c in vc] for r in rows])))
    _atomic(os.path.join(a.out_dir, "proxy_pc_spearman.json"), lambda f: json.dump(
        {"definition": __doc__, "name": a.name, "n": len(rows), "ks": ks, "eps": EPS, "alpha": a.alpha, "test": f"two-sided permutation (n_perm {N_PERM}, seed 0, ties kept) -> spearman_p; scipy t-approx -> spearman_p_t", "min_n_sig": MIN_N_SIG,
         "inputs": {"list": a.list, "scores_dir": a.scores_dir, "videophy": a.videophy, "wmreward": a.wmreward}, "metrics": res, "videos": rows},
        f, ensure_ascii=False, indent=1))
    print(f"[proxy_pc] {a.name}: 표 → {a.out_dir}/proxy_pc_spearman.csv ({len(rows)} 영상)", flush=True)
    for n, v in res.items():
        print(f"  {v['label']:>9}  ρ {v['spearman_rho']}  p {v['spearman_p']}{'  *' if v['sig'] else ''}", flush=True)
    return 0


# ---------------------------------------------------------------- merge
def cmd_merge(a):
    if not 0 < a.alpha < 1:
        raise SystemExit("[proxy_pc] --alpha 는 0 과 1 사이")
    for fn in ("proxy_pc_spearman_table.csv", "proxy_pc_spearman_table.md"):   # 이번 merge 가 실패하면 옛 합친 표도 남기지 않음 (Codex r2)
        p = os.path.join(a.out_dir, fn)
        if os.path.exists(p):
            os.remove(p)
    dbs = []
    for s in a.db:
        if "=" not in s:
            raise SystemExit(f"[proxy_pc] --db 는 <이름>=<json 경로>: {s}")
        name, path = s.split("=", 1)
        dbs.append((name, json.load(open(path, encoding="utf-8")) if os.path.exists(path) else None))
    want_p = f"permutation n_perm={N_PERM} seed=0"   # 다른 p 방법·설정의 옛 표를 같은 범례로 합치지 않음 (Codex overlap r1)
    badp = {d: sorted({m.get("p_method") for m in j["metrics"].values()}) for d, j in dbs if j and any(m.get("p_method") not in (want_p, want_p + " cluster=scene") for m in j["metrics"].values())}
    if badp:
        print(f"[proxy_pc] p 계산 방법이 다른 DB 표: {badp} (요청 {want_p}) → 합친 표를 쓰지 않음 (그 DB 의 table 을 다시)", flush=True)
        return 2
    ks = {d: tuple(j["ks"]) for d, j in dbs if j}
    if a.ks:
        want = tuple(sorted({int(x) for x in a.ks.split(",") if x.strip()}))
        bad = {d: k for d, k in ks.items() if k != want}
        if bad:
            print(f"[proxy_pc] DB 마다 k 가 다름 (요청 {want}): {bad} → 합친 표를 쓰지 않음 (그 DB 를 같은 PS_KS 로 다시)", flush=True)
            return 2
    order = []
    for _, j in dbs:
        for n in (j or {}).get("metrics", {}):
            if n not in order:
                order.append(n)
    if not order:
        print("[proxy_pc] 모을 DB 표가 아직 없음 → 합친 표를 쓰지 않음", flush=True)
        return 3
    key = lambda n: (0, 0) if n == "full_vjs" else (1, 0) if n == "wmreward" else (2, int(n[3:]) if n[3:].isdigit() else 0)
    order.sort(key=key)
    fmt = lambda x: "—" if x is None else f"{x:.3f}"
    csv_rows, md = [], []
    head = ["proxy"] + [f"{d} {c}" for d, _ in dbs for c in ("rho", "p", "p_scene", "sig", "n")]
    md.append("| Proxy | " + " | ".join(f"{d} ρ ↑" for d, _ in dbs) + " |")
    md.append("|---|" + "---:|" * len(dbs))
    for n in order:
        cr, mr = [n], [label(n)]
        for _, j in dbs:
            m = (j or {}).get("metrics", {}).get(n)
            if not m:
                cr += ["", "", "", "", ""]; mr.append("—"); continue
            rho, pv = m["spearman_rho"], m["spearman_p"]
            psc = m.get("spearman_p_scene")
            sig = pv is not None and pv < a.alpha and m["n"] >= MIN_N_SIG and (psc is None or psc < a.alpha)   # table 과 같은 규칙
            cr += [rho, pv, "" if psc is None else psc, int(sig), m["n"]]
            cell = f"**{fmt(rho)}**\\*" if sig else fmt(rho)
            mr.append(cell + (f" (p 영상 {fmt(pv)} / 장면 {fmt(psc)})" if psc is not None else ""))
        csv_rows.append(cr); md.append("| " + " | ".join(mr) + " |")
    ns = ", ".join(f"{d} n={j['n']}" if j else f"{d} 아직 없음" for d, j in dbs)
    # 필터링 비교 표 (상·하위 10 % 겹침): DB 마다 "상위∩PC상위 ↑ / 하위∩PC하위 ↑ / 반대 겹침 ↓"
    md.append(""); md.append("| Proxy | " + " | ".join(f"{d} 상위∩PC상위 ↑ / 하위∩PC하위 ↑ / 반대 ↓" for d, _ in dbs) + " |")
    md.append("|---|" + "---:|" * len(dbs))
    for n in order:
        mr = [label(n)]
        for _, j in dbs:
            m = (j or {}).get("metrics", {}).get(n)
            mr.append(f"{m['top_pc_top']} / {m['bot_pc_bot']} / {m['opposite']}" if m and "top_pc_top" in m else "—")
        md.append("| " + " | ".join(mr) + " |")
    ch = ", ".join(f"{d} k={next(iter(j['metrics'].values())).get('k')} 우연 {next(iter(j['metrics'].values())).get('chance')}" for d, j in dbs if j)
    md.append(f"겹침 = proxy 상·하위 10 % 영상 대 PC 상·하위 10 % 영상의 겹친 수 (반대 = 상위∩PC하위 + 하위∩PC상위). {ch}.")
    md.append("")
    md.append(f"Spearman ρ (proxy 대 VideoPhy PC, 영상 단위, 같은 값은 평균 순위). 굵게·\\* = 양쪽 순열 p < {a.alpha:g} (순열 {N_PERM} 번, 동점 보존) 이고 n ≥ {MIN_N_SIG}. {ns}.")
    if any(j and any("spearman_p_scene" in mm and mm["spearman_p_scene"] is not None for mm in j["metrics"].values()) for _, j in dbs):
        md.append("IntPhys 2 (장면 100 × Possible·Impossible 짝) 는 p 를 둘 다 실음, 굵게는 둘 다 < α 일 때만.")
        md.append("- p 영상: 귀무 = 영상 200 개의 proxy 와 PC 가 서로 무관 (영상을 독립으로 보고 PC 를 영상 단위로 섞음).")
        md.append("- p 장면: 귀무 = 장면과 PC 가 무관 (장면 짝째 PC 를 다른 장면으로 옮기되 Possible 은 Possible 자리로; 같은 장면 두 영상의 의존을 유지).")
    _atomic(os.path.join(a.out_dir, "proxy_pc_spearman_table.csv"), lambda f: (csv.writer(f).writerow(head), csv.writer(f).writerows(csv_rows)))
    _atomic(os.path.join(a.out_dir, "proxy_pc_spearman_table.md"), lambda f: f.write("\n".join(md) + "\n"))
    print("\n".join(md), flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("genlist"); s.add_argument("--gen_list", required=True); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--n", type=int, default=100); s.add_argument("--out", required=True)
    s = sub.add_parser("cands"); s.add_argument("--list", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("table"); s.add_argument("--name", required=True); s.add_argument("--list", required=True); s.add_argument("--scores_dir", required=True)
    s.add_argument("--videophy", required=True); s.add_argument("--wmreward", required=True); s.add_argument("--ks", default="1,2,4,8,16")
    s.add_argument("--out_dir", required=True); s.add_argument("--alpha", type=float, default=0.05)
    s.add_argument("--n", type=int, default=0, help="있으면 목록 영상 수가 이것과 같아야 함")
    s.add_argument("--cluster_scene", type=int, default=0, choices=[0, 1], help="1 = 목록의 scene 이 겹치면 장면 단위 순열 p (IntPhys 2 짝)")
    s = sub.add_parser("merge"); s.add_argument("--db", action="append", required=True); s.add_argument("--out_dir", required=True)
    s.add_argument("--alpha", type=float, default=0.05); s.add_argument("--ks", default="", help="있으면 모든 DB 표의 k 가 이것과 같아야 함")
    a = ap.parse_args(argv)
    return {"genlist": cmd_genlist, "cands": cmd_cands, "table": cmd_table, "merge": cmd_merge}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
