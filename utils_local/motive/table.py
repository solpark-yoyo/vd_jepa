"""[motive] arm 비교 표 (CPU): 주 표 (VideoPhy SA·PC, VideoPhy-2 SA·PC) · 보조 표 (VideoPhy-2 평균·Dynamic degree·PhyGenBench) · VoE vs MOTIVE 판정.

  python -m utils_local.motive.table \
      --arm base=vp2:<…>/videophy2_per_video.csv,vp:<…>/videophy_per_video.csv,dd:<…>/dynamic_degree.jsonl[,pgb:<…>/phygenbench.json] \
      --arm motive=vp2:…(FT seed 0) --arm motive=vp2:…(FT seed 1) … --base base [--ours voe_surprise] [--compare voe_surprise:motive] \
      --n_boot 10000 --seed 0 --out_dir <workdir/…/_tables/…>
--arm 꼴: <이름>=<원천>:<파일>[,<원천>:<파일>…]. 같은 이름을 여러 번 = 그 arm 의 FT seed 여러 개 (seed 마다 한 번).
  원천: vp2 (videophy_eval --bench videophy2 의 per_video csv: video, sa, pc 1–5) · vp (--bench videophy: sa, pc 0–1) ·
        dd (dynamic_degree.jsonl: video, dynamic 0/1) · pgb (phygenbench_eval 의 phygenbench.json: Avg; 보조 표에만, CI 없음).
  모든 arm·seed 가 같은 원천 묶음을 가져야 함.
주 표 (탑티어 논문 평가 그대로, 임의 지표 없음; 사용자 규칙): VideoPhy SA·PC = 점수 ≥ 0.5 비율 (VideoPhy 공식 집계),
  VideoPhy-2 SA·PC = 점수 ≥ 4 비율 (VideoPhy-2 공식 calculate_mean). 값 0–1 소수 2 자리 + [95% CI].
  행 순서 base, full FT, random, motion mag, V-JEPA feat, WMReward, MOTIVE w/o MM, MOTIVE, ours (VoE surprise) (모르는 arm 은 뒤에).
  wmreward·vjepa_feat (2026-11-30 추가 baseline) 는 baseline 묶음, 판정 파일에 VoE − 각각 (compare_voe_surprise_vs_*), compare.md 결합 판정 아래 참고 줄.
  최고 표시 = physbench/b19_table 과 같은 방식: baseline 묶음과 ours 묶음 (--ours, 기본 voe_surprise) 각각의 최고 행 이름 뒤에 <sup>*</sup>
  (기준 = VideoPhy-2 PC≥4, 동률이면 VideoPhy-2 SA≥4 → VideoPhy PC → VideoPhy SA, 그래도 같으면 모두).
CI: FT seed 하나 = 영상 재표집 (arm_eval.boot), 여러 개 = seed × 영상 2 단계 bootstrap (boot2; --seed_ids 로 ID·순서가 같음을 확인한 arm 끼리 seed 도 짝).
판정 글 (--verdict 1) 은 --n_boot ≥ 1000 일 때만.
짝 차이 (arm − base, 그리고 --compare A:B 의 A − B) = 같은 video 이름끼리, bootstrap 95% CI + 부호 검정 p (양쪽, 동점 제외) — arm_eval.sign_p.
판정 (compare_<A>_vs_<B>.{json,md}): 주 지표 VideoPhy-2 PC≥4 의 CI 하한 > 0 → "<A> 가 더 높음", 상한 < 0 → "<B> 가 더 높음",
  아니면 "유의한 차이를 확인하지 못함 (CI 가 0 포함)" (Codex r2: 동등성을 주장하지 않음). SA≥4·VideoPhy SA·PC 도 같은 줄, Dynamic degree 는 보조 줄.
  compare.{json,md} = motive_body.sh 머리말의 판정 기준 짝 전부 (CRITERIA: VoE·MOTIVE 각각 − base·random·motion_magnitude·full_ft,
  MOTIVE − motive_wo_motion_mask, VoE − MOTIVE; 있는 arm 만), 기준마다 판정 한 줄. full_ft 줄은 "대가가 있다 / 근거 없음 / 더 좋다" 로 읽음.
  --verdict 0 (online 기능 확인) 이면 숫자는 그대로, 판정 글 = "기능 확인, 판정 없음".
  결합 판정 (compare.json combined, compare.md 첫머리; Codex r3): VoE·MOTIVE 각각, VideoPhy-2 PC≥4 의 짝 CI 하한이 base·random·motion_magnitude
  모두에 대해 > 0 → "예", 하나라도 상한 < 0 → "아니오", 그 밖 → "확인하지 못함", arm 이 빠지면 "판정 보류". full_ft 는 비교 줄만 (비열등성 검정 없음).
검사: 원천마다 모든 arm·seed 의 영상 집합이 base 와 같아야 함 (다르면 멈춤), 점수가 유한하지 않은 줄도 멈춤.
--pairs A:B (2026-12-02): 임의 arm 쌍의 compare_<A>_vs_<B>.{md,json} (같은 compare: CI = seed × 영상 2 단계 bootstrap, p = 영상마다 seed 평균 차이의 부호 검정)
  + seed_table.{md,json} (arm × FT seed 값·seed 평균·seed 별 차이). --pairs·--note 가 없으면 다른 출력은 옛 판과 같음.
출력 (<out_dir>, tmp → rename): table.{md,json} (주), aux_table.{md,json} (보조), compare_<A>_vs_<B>.{md,json} (두 arm 이 있을 때).
"""
import argparse
import csv
import json
import math
import os
import re
import sys

import numpy as np

from utils_local.phyco.arm_eval import boot, read_vp, sign_p

SOURCES = ("man", "vp2", "vp", "dd", "pgb")
RANGE = {"vp2": (1.0, 5.0), "vp": (0.0, 1.0)}           # 밖 (VideoPhy-2 공식 inference 의 파싱 실패 0 등) = sentinel → 표를 만들지 않음
DISPLAY = {"base": "base", "full_ft": "full FT", "random": "random", "motion_magnitude": "motion mag",
           "vjepa_feat": "V-JEPA feat", "wmreward": "WMReward",
           "motive_wo_motion_mask": "MOTIVE w/o MM", "motive": "MOTIVE", "voe_surprise": "ours (VoE surprise)",
           "voe_ftwin": "VoE (FT 구간)", "wmreward_ftwin": "WMReward (FT 구간)", "vjepa_feat_ftwin": "V-JEPA feat (FT 구간)"}
FTWIN = ("voe_ftwin", "wmreward_ftwin", "vjepa_feat_ftwin")             # 2026-12-02: 최고 표시 묶음 밖 (기존 행의 표시가 바뀌지 않게), 맨 아래 행
ORDER = [n for n in DISPLAY if n not in FTWIN]                          # 9 arm (vbench_table 도 씀: 거기 행이 늘지 않게)
ROWS = ORDER + list(FTWIN)
ge = lambda t: (lambda v: float(v >= t))
# (key, 원천, (sa, pc) 자리, 영상 값 변환, md 머리)
MAIN = [("vp_sa", "vp", 0, ge(0.5), "VideoPhy SA↑"), ("vp_pc", "vp", 1, ge(0.5), "VideoPhy PC↑"),
        ("vp2_sa4", "vp2", 0, ge(4), "VideoPhy-2 SA↑"), ("vp2_pc4", "vp2", 1, ge(4), "VideoPhy-2 PC↑")]
AUX = [("vp2_sa", "vp2", 0, float, "VideoPhy-2 SA 평균 (1–5)"), ("vp2_pc", "vp2", 1, float, "VideoPhy-2 PC 평균 (1–5)"),
       ("dd", "dd", 0, float, "Dynamic degree")]
BEST_KEYS = ("vp2_pc4", "vp2_sa4", "vp_pc", "vp_sa")
CMP_KEYS = ("vp2_pc4", "vp2_sa4", "vp_sa", "vp_pc")


NAME_RX = re.compile(r"\A[A-Za-z][A-Za-z0-9_]*\Z")
MIN_BOOT_VERDICT = 1000                                                 # 판정 글을 낼 때의 최소 bootstrap 횟수


def check_seed_ids(specs, arms, base, pairs):
    """--seed_ids <arm>=0,1,… → {arm: [ID]}. FT seed 수가 같고 2 이상인 arm 들은 boot2 가 같은 자리끼리 짝으로 재표집하므로 ID·순서가 같아야 함
    (없거나 다르면 멈춤). 수가 다른 arm 끼리는 따로 재표집 (seed_note), 단 --pairs 의 두 arm 은 base 가 아니면 ID·순서가 같아야 함."""
    ids = {}
    for sp in specs:
        n, eq, v = sp.partition("="); L = v.split(",")
        if not eq or n not in arms or n == base or n in ids or len(L) != len(arms[n]) or len(set(L)) != len(L) or not all(x.isdigit() for x in L):
            raise SystemExit(f"[motive.table] --seed_ids {sp}: <FT arm>=<ID>,… (arm 마다 한 번, --arm 을 준 수·순서대로, 겹치지 않게)")
        ids[n] = L
    ft = [n for n in arms if n != base]
    need = {n for n in ft if len(arms[n]) > 1 and sum(len(arms[m]) == len(arms[n]) for m in ft) > 1} | {n for p in pairs for n in p if n != base}
    miss = sorted(need - set(ids))
    if miss:
        raise SystemExit(f"[motive.table] FT seed 짝을 확인하려면 --seed_ids 가 필요함: {miss}")
    for n in need:
        for m in need:
            if ids[n] != ids[m] and (len(ids[n]) == len(ids[m]) > 1 or (n, m) in pairs):
                raise SystemExit(f"[motive.table] FT seed ID·순서가 다름: {n} {ids[n]} ≠ {m} {ids[m]} → seed 짝 bootstrap 을 하지 않음")
    return ids


def parse_arm(spec):
    if "=" not in spec:
        raise SystemExit(f"[motive.table] --arm 은 <이름>=<원천>:<파일>,…: {spec}")
    name, rest = spec.split("=", 1)
    if not name or not rest:
        raise SystemExit(f"[motive.table] --arm 이름·파일이 비었음: {spec}")
    if not NAME_RX.match(name):                                        # 출력 파일 이름에 들어감 (Codex r1 seed_res)
        raise SystemExit(f"[motive.table] arm 이름은 영문으로 시작하는 영문·숫자·_ 만: {name!r}")
    src = {}
    for part in rest.split(","):
        k, sep, p = part.partition(":")
        if not sep or k not in SOURCES or not p:
            raise SystemExit(f"[motive.table] --arm {name}: 원천은 {SOURCES} 중 하나 <원천>:<파일>: {part}")
        if k in src:
            raise SystemExit(f"[motive.table] --arm {name}: 원천 {k} 가 두 번")
        src[k] = p
    return name, src


def read_strict_vp(path, what):
    """read_vp (arm_eval) + 빠뜨린 줄 검사: 유한하지 않거나 읽을 수 없는·겹친 줄이 있으면 멈춤."""
    d = read_vp(path)
    if d is None:
        raise SystemExit(f"[motive.table] {what}: 파일 없음 ({path})")
    n = sum(1 for _ in csv.DictReader(open(path, newline="")))
    if n != len(d):
        raise SystemExit(f"[motive.table] {what}: 점수가 유한하지 않은·겹친 영상 {n - len(d)} 줄 ({path})")
    return d


def read_dd(path, what):
    if not os.path.isfile(path):
        raise SystemExit(f"[motive.table] {what}: 파일 없음 ({path})")
    out = {}
    for line in open(path):
        if not line.strip():
            continue
        x = json.loads(line)
        v, d = os.path.basename(str(x.get("video", ""))), x.get("dynamic")
        if not v or d not in (0, 1) or v in out:
            raise SystemExit(f"[motive.table] {what}: 잘못된·겹친 줄 {line.strip()[:80]}")
        out[v] = (float(d),)
    return out


def read_manifest(path, what):
    """생성 manifest (arm_eval captions 의 captions.csv 또는 gen list.csv): video 파일 이름 집합."""
    if not os.path.isfile(path):
        raise SystemExit(f"[motive.table] {what}: manifest 없음 ({path})")
    rows = list(csv.DictReader(open(path, newline="")))
    vids = [os.path.basename(r["video"]) for r in rows]
    if not vids or len(set(vids)) != len(vids):
        raise SystemExit(f"[motive.table] {what}: manifest 가 비었거나 video 가 겹침 ({path})")
    cols = rows[0].keys()
    col = "caption" if "caption" in cols else ("prompt" if "prompt" in cols else None)
    if col is None:
        raise SystemExit(f"[motive.table] {what}: manifest 에 caption·prompt 열이 없음 ({path}) → 짝 확인 불가")
    caps = {v: (r.get(col) or "").strip() for v, r in zip(vids, rows)}
    empty = [v for v, c in caps.items() if not c]
    if empty:
        raise SystemExit(f"[motive.table] {what}: manifest 의 {col} 가 빈 영상 {len(empty)} 개 (예 {empty[:3]}) → 짝 확인 불가 (Codex r1 newarms)")
    return caps                                                         # video → caption (짝 확인용)


def read_pgb(path, what):
    if not os.path.isfile(path):
        raise SystemExit(f"[motive.table] {what}: 파일 없음 ({path})")
    v = json.load(open(path)).get("Avg")
    if not isinstance(v, (int, float)) or not math.isfinite(v):
        raise SystemExit(f"[motive.table] {what}: Avg 가 없음 ({path})")
    return float(v)


def load(arms):
    """arms: {이름: [src dict (seed 마다)]} → {이름: [{원천: data}]}."""
    rd = {"man": read_manifest, "vp2": read_strict_vp, "vp": read_strict_vp, "dd": read_dd, "pgb": read_pgb}
    return {n: [{k: rd[k](p, f"{n}#{i} {k}") for k, p in src.items()} for i, src in enumerate(seeds)] for n, seeds in arms.items()}


def per_video(data, name, key, k, col, f, vids):
    """영상마다 FT seed 평균 (seed 하나면 그 값)."""
    return [float(np.mean([f(s[k][v][col]) for s in data[name]])) for v in vids]


def per_seed(data, name, k, col, f, vids):
    """[FT seed 수, 영상 수] 행렬 (2 단계 bootstrap 용)."""
    return np.array([[f(s[k][v][col]) for v in vids] for s in data[name]], float)


def boot2(ma, mb, n_boot, seed):
    """seed × 영상 2 단계 bootstrap (Codex r4): 회마다 영상 index 를 한 번 재표집 (두 arm 이 같은 영상 = 짝), FT seed 를 재표집
    (두 arm 의 seed 수가 같으면 같은 seed ID 끼리 짝 — --arm 을 seed 순서대로 줌 (motive_body 의 SEEDS 순서); 다르면 arm 마다 따로) →
    mean(A[seeds_a][:, vids]) − mean(B[seeds_b][:, vids]) (mb 없으면 A 만). 95% percentile CI."""
    rng = np.random.default_rng(seed)
    V = ma.shape[1]; out = []
    same = mb is not None and len(ma) == len(mb) and len(ma) > 1        # 두 arm 의 seed 목록이 같으면 (같은 SEEDS 순서) seed 짝을 보존: 같은 index 를 함께 재표집
    for _ in range(n_boot):
        vi = rng.integers(0, V, V)
        sa = rng.integers(0, len(ma), len(ma))
        x = ma[sa][:, vi].mean()
        if mb is not None:
            sb = sa if same else rng.integers(0, len(mb), len(mb))
            x -= mb[sb][:, vi].mean()
        out.append(x)
    return [float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))]


def paired(x, y, n_boot, seed, mx=None, my=None):
    """짝 차이: 평균·부호 p 는 영상마다 FT seed 평균의 차이. CI 는 seed 가 둘 이상인 arm 이 있으면 boot2 (seed × 영상), 아니면 arm_eval.boot (영상)."""
    d = [a - b for a, b in zip(x, y)]
    two = mx is not None and my is not None and (len(mx) > 1 or len(my) > 1)
    ci = boot2(mx, my, n_boot, seed) if two else boot(d, n_boot, seed)
    return {"diff": float(np.mean(d)), "ci95": ci, "p": sign_p(d), "n_pos": int(sum(z > 0 for z in d)), "n_neg": int(sum(z < 0 for z in d)),
            "ci_method": "seed×video bootstrap" if two else "video bootstrap"}


def build(arms, base, n_boot, seed, ours=("voe_surprise",)):
    if base not in arms:
        raise SystemExit(f"[motive.table] base arm {base} 없음 (arm: {list(arms)})")
    keys = set(arms[base][0])
    for name, seeds in arms.items():
        for i, src in enumerate(seeds):
            if set(src) != keys:
                raise SystemExit(f"[motive.table] {name}#{i} 의 원천 {sorted(src)} ≠ base {sorted(keys)}")
    if "man" not in keys:
        raise SystemExit("[motive.table] 원천 man (생성 manifest captions.csv) 이 필요함 (영상 집합 기준)")
    data = load(arms)
    ref = set(data[base][0]["man"])                               # 기준 = base 의 생성 manifest
    vids = {}
    for k in sorted(keys - {"pgb"}):
        for name in arms:
            for i, s in enumerate(data[name]):
                cur = set(s[k])
                if cur != ref:
                    raise SystemExit(f"[motive.table] {name}#{i} {k}: 영상 집합이 생성 manifest (base) 와 다름 (manifest 에만 {sorted(ref - cur)[:3]}, "
                                     f"{k} 에만 {sorted(cur - ref)[:3]}; {len(ref - cur)}·{len(cur - ref)} 개) → 빠진 영상을 생성·평가한 뒤 다시")
        vids[k] = sorted(ref)
    cap0 = data[base][0]["man"]                                    # 짝 = 같은 파일 이름 + 같은 caption (Codex r5)
    for name in arms:
        for i, s in enumerate(data[name]):
            diff = [v for v in ref if s["man"][v] != cap0[v]]
            if diff:
                raise SystemExit(f"[motive.table] {name}#{i}: manifest caption 이 base 와 다른 영상 {len(diff)} 개 (예 {sorted(diff)[:3]}) → 다른 prompt 를 짝 짓지 않음")
    bad = []                                                      # 범위 밖 점수 (VideoPhy-2 파싱 실패 0 등): 평균·CI 에 넣지 않고 멈춤
    for name in arms:
        for i, s in enumerate(data[name]):
            for k, (lo, hi) in RANGE.items():
                if k in s:
                    bad += [(f"{name}#{i}", k, v, sc) for v, sc in sorted(s[k].items()) if not all(lo <= x <= hi for x in sc)]
    if bad:
        raise SystemExit(f"[motive.table] 범위 밖 점수 (VideoPhy-2 1–5 · VideoPhy 0–1; 파싱 실패 sentinel) {len(bad)} 개 → 그 영상을 다시 평가한 뒤 표: "
                         + "; ".join(f"{a} {k} {v} {sc}" for a, k, v, sc in bad[:20]))
    names = sorted(arms, key=lambda n: (ROWS.index(n) if n in ROWS else len(ROWS), n))
    res = {"base": base, "n_boot": n_boot, "seed": seed, "n_videos": {k: len(v) for k, v in vids.items()},
           "n_ft_seeds": {n: len(arms[n]) for n in names}, "files": {n: arms[n] for n in names}, "arms": {}, "vals": {}, "mats": {}}
    for name in names:
        row, vals, mats = {"display": DISPLAY.get(name, name), "group": "ours" if name in ours else "ft_window" if name in FTWIN else "baseline"}, {}, {}
        for key, k, col, f, _ in MAIN + AUX:
            if k not in keys:
                continue
            v = per_video(data, name, key, k, col, f, vids[k]); vals[key] = v
            mt = per_seed(data, name, k, col, f, vids[k]); mats[key] = mt
            row[key] = float(np.mean(v)); row[key + "_ci95"] = boot2(mt, None, n_boot, seed) if len(mt) > 1 else boot(v, n_boot, seed)
        if "pgb" in keys:
            row["pgb_avg"] = float(np.mean([s["pgb"] for s in data[name]]))
        res["arms"][name] = row; res["vals"][name] = vals; res["mats"][name] = mats
    for name in names:
        if name == base:
            continue
        for key in res["vals"][name]:
            pr = paired(res["vals"][name][key], res["vals"][base][key], n_boot, seed, res["mats"][name][key], res["mats"][base][key])
            res["arms"][name].update({key + "_diff": pr["diff"], key + "_diff_ci95": pr["ci95"], key + "_p": pr["p"]})
    res["best"] = sorted(best_rows(res))
    return res


def best_rows(res):
    """b19_table.group_best 와 같은 방식: 묶음마다 기준 지표 최고 행 (동률이면 다음 지표, 끝까지 같으면 모두)."""
    out = set()
    for g in ("baseline", "ours"):
        cand = [n for n, r in res["arms"].items() if r["group"] == g]
        for k in BEST_KEYS:
            if not cand or k not in res["arms"][cand[0]]:
                continue
            top = max(round(res["arms"][n][k], 9) for n in cand)
            cand = [n for n in cand if round(res["arms"][n][k], 9) == top]
        out |= set(cand)
    return out


NO_SIG = "유의한 차이를 확인하지 못함 (CI 가 0 포함)"
NO_VERDICT = "기능 확인, 판정 없음"
SHORT = {"voe_surprise": "VoE", "motive": "MOTIVE", "wmreward": "WMReward", "vjepa_feat": "V-JEPA feat"}
# 판정 기준 (motive_body.sh 머리말과 같은 규칙): (A, B, 뜻) — A − B 의 VideoPhy-2 PC≥4 CI 로 한 줄씩
CRITERIA = [(a, b, why) for a in ("voe_surprise", "motive") for b, why in (
    ("base", "선택 효과 (FT 없는 base 대비)"), ("random", "선택 효과 (같은 크기 무작위 대비)"),
    ("motion_magnitude", "움직임 양이 아닌 기여도의 효과 (motion 크기 상위 대비)"),
    ("full_ft", "10% 선택 대 pool 전부 FT"), ("motive_wo_motion_mask", "motion mask 기여 (MOTIVE 만)"), ("motive", "ours (VoE) 대 MOTIVE"),
    ("wmreward", "참고: WMReward surprise 선택 대비"), ("vjepa_feat", "참고: V-JEPA embedding 선택 대비"))
    if not (b == "motive_wo_motion_mask" and a != "motive") and a != b and not (b == "motive" and a != "voe_surprise")]
CRITERIA += [(a, b, f"참고: 점수 구간 (가운데 4 초 − FT 구간), {a}") for a, b in (("voe_surprise", "voe_ftwin"), ("wmreward", "wmreward_ftwin"), ("vjepa_feat", "vjepa_feat_ftwin"))]
CRITERIA += [(a, b, "참고: FT 구간 점수 arm") for a, b in (("voe_ftwin", "motive"), ("voe_ftwin", "random"), ("wmreward_ftwin", "random"))]


def verdict(ci, a, b):
    if ci[0] is not None and ci[0] > 0:
        return f"{a} 가 더 높음"
    if ci[1] is not None and ci[1] < 0:
        return f"{b} 가 더 높음"
    return NO_SIG


def full_ft_reading(ci, a):
    """머리말 판정 (1) 의 full_ft 줄: 선택 arm 이 full_ft 이상인지."""
    if ci[1] is not None and ci[1] < 0:
        return "full FT 가 더 높음 → 선택은 data 를 줄이는 대가가 있다"
    if ci[0] is not None and ci[0] > 0:
        return f"{a} 가 더 높음 → 10% 선택이 전부 FT 보다 좋다"
    return f"{NO_SIG} → full FT 보다 낮다는 근거 없음 (전부 FT 만큼일 수 있음)"


def boot_words(methods):
    """CI 설명 글 (실제 ci_method): FT seed 하나면 옛 글 그대로."""
    return "seed × 영상 2 단계 bootstrap" if "seed×video bootstrap" in set(methods) else "영상 단위 bootstrap"


def compare(res, a, b, n_boot, seed, judge=True):
    A, B = res["vals"][a], res["vals"][b]
    da, db = SHORT.get(a, DISPLAY.get(a, a)), SHORT.get(b, DISPLAY.get(b, b))
    out = {"a": a, "b": b, "n_boot": n_boot, "seed": seed, "n_ft_seeds": {a: res["n_ft_seeds"][a], b: res["n_ft_seeds"][b]}, "metrics": {}}
    for key in [k for k in CMP_KEYS + ("dd",) if k in A]:
        pr = paired(A[key], B[key], n_boot, seed, res["mats"][a][key], res["mats"][b][key])
        out["metrics"][key] = dict(pr, mean_a=float(np.mean(A[key])), mean_b=float(np.mean(B[key])), n=len(A[key]),
                                   verdict=verdict(pr["ci95"], da, db) if judge else NO_VERDICT)
    if "vp2_pc4" not in out["metrics"]:
        raise SystemExit("[motive.table] compare: VideoPhy-2 (vp2) 원천이 없음")
    out["verdict"] = out["metrics"]["vp2_pc4"]["verdict"]
    if b == "full_ft":
        out["reading"] = full_ft_reading(out["metrics"]["vp2_pc4"]["ci95"], da) if judge else NO_VERDICT
    head = {k: h for k, _, _, _, h in MAIN + AUX}
    f2 = lambda x: "—" if x is None else f"{x:+.3f}"
    lines = [f"판정 (주 지표 VideoPhy-2 PC≥4, {da} − {db}): **{out.get('reading', out['verdict'])}**", "",
             f"짝 = 같은 video 이름 (prompt·gen seed), FT seed 평균 ({da} {out['n_ft_seeds'][a]} 개, {db} {out['n_ft_seeds'][b]} 개) 뒤 "
             f"{boot_words(m['ci_method'] for m in out['metrics'].values())} {n_boot} 회 (seed {seed}) 95% CI, p = 부호 검정 (양쪽, 동점 제외).", "",
             f"| 지표 | {da} | {db} | Δ [95% CI] | p | 판정 |", "|---|---|---|---|---|---|"]
    for key, m in out["metrics"].items():
        tag = " (보조: 움직임을 줄여 물리가 좋아 보이는지)" if key == "dd" else ""
        lines.append(f"| {head[key]}{tag} | {m['mean_a']:.2f} | {m['mean_b']:.2f} | {f2(m['diff'])} [{f2(m['ci95'][0])}, {f2(m['ci95'][1])}] | "
                     f"{m['p']:.3g} | {m['verdict']} |")
    return out, "\n".join(lines) + "\n"


COMBINED_REFS = ("base", "random", "motion_magnitude")
REF_EXTRA = ("wmreward", "vjepa_feat")                                  # 결합 판정 밖 참고 비교 (2026-11-30 추가 baseline)


def combined(crit, a, present, judge=True):
    """결합 판정 (motive_body.sh 머리말 (1)): A 의 VideoPhy-2 PC≥4 가 base·random·motion_magnitude **모두** 보다 높음 (짝 CI 하한 > 0) → 예,
    하나라도 낮음 (상한 < 0) → 아니오, 그 밖 → 확인하지 못함. arm 이 빠지면 보류. full_ft 는 비교 줄만 (비열등성 검정은 하지 않음)."""
    miss = [b for b in COMBINED_REFS if b not in present]
    if miss:
        return {"verdict": f"판정 보류 (arm 없음: {', '.join(miss)})", "refs": {}}
    cis = {b: crit[(a, b)]["metrics"]["vp2_pc4"]["ci95"] for b in COMBINED_REFS}
    if not judge:
        return {"verdict": NO_VERDICT, "refs": cis}
    lo = [b for b, ci in cis.items() if ci[1] is not None and ci[1] < 0]
    unk = [b for b, ci in cis.items() if not (ci[0] is not None and ci[0] > 0)]
    if lo:
        v = f"아니오 ({', '.join(DISPLAY[b] for b in lo)} 보다 낮음)"
    elif unk:
        v = f"확인하지 못함 (CI 가 0 포함: {', '.join(DISPLAY[b] for b in unk)})"
    else:
        v = "예 (base·random·motion mag 모두보다 높음)"
    return {"verdict": v, "refs": cis}


def compare_all(res, n_boot, seed, judge=True):
    """머리말 판정 기준의 짝 전부 (있는 arm 만): VoE·MOTIVE 각각 − base·random·motion_mag·full_ft (+ MOTIVE − w/o MM, VoE − MOTIVE) + 결합 판정."""
    out, body, crit = {"criteria": [], "combined": {}}, [], {}
    for a, b, why in CRITERIA:
        if a in res["vals"] and b in res["vals"]:
            o, m = compare(res, a, b, n_boot, seed, judge)
            o["criterion"] = why; out["criteria"].append(o); crit[(a, b)] = o
            body += [f"## {why}: {SHORT.get(a, DISPLAY.get(a, a))} − {SHORT.get(b, DISPLAY.get(b, b))}", "", m]
    head = [f"# 판정 기준별 짝 비교 ({'판정 줄 있음' if judge else NO_VERDICT})", "",
            "결합 판정 (주 지표 VideoPhy-2 PC≥4): 선택 arm 이 base·random·motion mag **모두**보다 짝 CI 하한 > 0 → 예, 하나라도 상한 < 0 → 아니오, "
            "그 밖 → 확인하지 못함. full FT 는 비교 줄만 (비열등성 검정은 하지 않음).", ""]
    for a in ("voe_surprise", "motive"):
        if a in res["vals"]:
            c = combined(crit, a, res["vals"], judge); out["combined"][a] = c
            head.append(f"- **{SHORT.get(a, a)}**: {c['verdict']}")
            for b in REF_EXTRA:                                          # 참고 줄 (결합 판정에 넣지 않음)
                if (a, b) in crit:
                    head.append(f"  - 참고 {SHORT.get(a, a)} − {DISPLAY[b]} (PC≥4): {crit[(a, b)]['verdict']}")
    return out, "\n".join(head + [""] + body)


def seed_table(res, pairs, sid):
    """arm × FT seed 값 (MAIN 4 열) · seed 평균, 그리고 짝마다 seed 별 차이 (CI·p 는 compare_<A>_vs_<B>)."""
    keys = [m[0] for m in MAIN if all(m[0] in x for x in res["mats"].values())]
    out = {"seed_ids": sid, "arms": {}, "pair_diff": {}}
    md = ["| arm | FT seed | " + " | ".join(m[4] for m in MAIN if m[0] in keys) + " |", "|---|---|" + "---:|" * len(keys)]
    for n, mats in res["mats"].items():
        S = len(mats[keys[0]]); d = DISPLAY.get(n, n); ids = ["—"] if n == res["base"] else sid.get(n, [f"#{i}" for i in range(S)])
        per = [{k: float(mats[k][i].mean()) for k in keys} for i in range(S)]
        mean = {k: float(mats[k].mean()) for k in keys}
        out["arms"][n] = {"per_seed": dict(zip(ids, per)), "mean": mean}
        for i, x in zip(ids, per):
            md.append(f"| {d} | {i} | " + " | ".join(f"{x[k]:.2f}" for k in keys) + " |")
        if S > 1:
            md.append(f"| {d} | 평균 | " + " | ".join(f"{mean[k]:.2f}" for k in keys) + " |")
    for x, y in pairs:
        X, Y = res["mats"][x], res["mats"][y]
        if res["base"] in (x, y):
            continue                                                  # base 는 FT seed 가 없음 → seed 별 차이를 내지 않음
        out["pair_diff"][f"{x}:{y}"] = {i: {k: float(X[k][j].mean() - Y[k][j].mean()) for k in keys} for j, i in enumerate(sid[x])}
        for i, v in out["pair_diff"][f"{x}:{y}"].items():
            md.append(f"| Δ {DISPLAY.get(x, x)} − {DISPLAY.get(y, y)} | {i} | " + " | ".join(f"{v[k]:+.2f}" for k in keys) + " |")
    return out, "\n".join(md) + "\n"


def cell(row, key):
    ci = row[key + "_ci95"]
    f = lambda x: "—" if x is None else f"{x:.2f}"
    return f"{f(row[key])} [{f(ci[0])}, {f(ci[1])}]"


def seed_note(res):
    """FT seed 수에 따른 CI 뜻 (Codex r4)."""
    ft = {n: k for n, k in res["n_ft_seeds"].items() if n != res["base"]}
    if not ft or max(ft.values()) == 1:
        return "FT seed 1 개 — seed 변동은 CI 에 반영 안 됨 (조건부 결과: 이 FT seed 의 모델에 대한 영상 bootstrap)."
    one = [DISPLAY.get(n, n) for n, k in ft.items() if k == 1]
    return ("FT seed 가 여럿인 arm 은 seed × 영상 2 단계 bootstrap (seed 재표집 → 영상 재표집; 짝 비교는 영상 index 를 공유) 으로 CI."
            + (f" seed 1 개인 arm ({', '.join(one)}) 은 그 seed 에 대한 조건부." if one else ""))


def to_md(res):
    cols = [m for m in MAIN if all(m[0] in r for r in res["arms"].values())]
    n = ", ".join(f"{k} {v}" for k, v in res["n_videos"].items() if k in ("vp", "vp2"))
    seeds = ", ".join(f"{res['arms'][k]['display']} {v}" for k, v in res["n_ft_seeds"].items())
    lines = ["| arm | " + " | ".join(m[4] for m in cols) + " |", "|---|" + "---:|" * len(cols)]
    for name, row in res["arms"].items():
        lines.append(f"| {row['display']}{'<sup>*</sup>' if name in res['best'] else ''} | " + " | ".join(cell(row, m[0]) for m in cols) + " |")
    bw = boot_words(["seed×video bootstrap" if max(res["n_ft_seeds"].values()) > 1 else ""])
    lines += ["", f"값 0–1 [{bw} 95% CI, {res['n_boot']} 회, seed {res['seed']}]. VideoPhy SA·PC = 점수 ≥ 0.5 비율, VideoPhy-2 SA·PC = 점수 ≥ 4 비율 "
              f"(같은 영상을 두 평가기로). 영상 수: {n}. FT seed 수: {seeds}.", seed_note(res),
              *(["(FT 구간) 행 = 점수를 FT 가 쓰는 처음 5.0625 초에서 잰 선택; 최고 표시 비교에서 뺀 참고 행."] if any(n in FTWIN for n in res["arms"]) else []),
              "<sup>*</sup> = baseline 묶음과 ours 묶음 각각의 최고 행 (VideoPhy-2 PC≥4, 동률은 VideoPhy-2 SA≥4 → VideoPhy PC → SA)."]
    return "\n".join(lines) + "\n"


def to_aux_md(res):
    cols = [m for m in AUX if all(m[0] in r for r in res["arms"].values())]
    has_pgb = all("pgb_avg" in r for r in res["arms"].values())
    lines = ["| arm | " + " | ".join(m[4] for m in cols) + (" | PhyGenBench Avg (오픈 경로) |" if has_pgb else " |"), "|---|" + "---:|" * (len(cols) + has_pgb)]
    for name, row in res["arms"].items():
        cs = []
        for m in cols:
            c = cell(row, m[0])
            if m[0] + "_diff" in row:
                ci = row[m[0] + "_diff_ci95"]; p = row[m[0] + "_p"]
                c += f"<br>Δ {row[m[0] + '_diff']:+.2f} [{ci[0]:+.2f}, {ci[1]:+.2f}] p={p:.3g}"
            cs.append(c)
        if has_pgb:
            cs.append(f"{row['pgb_avg']:.2f}")
        lines.append(f"| {row['display']} | " + " | ".join(cs) + " |")
    lines += ["", seed_note(res), f"보조 (주 표 밖). Δ = arm − {res['base']} (같은 영상 짝, bootstrap 95% CI, 부호 검정 p). Dynamic degree = VBench 공식 (RAFT), "
              "PhyGenBench = 오픈 경로 (GPT-4o 없음; FT seed 평균, CI 없음)."]
    return "\n".join(lines) + "\n"


def write(path, txt):
    from utils_local.motive.outpath import check_out
    check_out(path, "motive.table")                                    # 최종 파일 경로도 (Codex r1 seed_res)
    with open(f"{path}.tmp.{os.getpid()}", "w") as f:
        f.write(txt)
    os.replace(f"{path}.tmp.{os.getpid()}", path)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help="<이름>=vp2:<csv>,vp:<csv>,dd:<jsonl>[,pgb:<json>] (같은 이름 반복 = FT seed)")
    ap.add_argument("--base", default="base"); ap.add_argument("--ours", default="voe_surprise", help="ours 묶음 arm (쉼표; 최고 표시 묶음)")
    ap.add_argument("--compare", default="voe_surprise:motive,voe_surprise:wmreward,voe_surprise:vjepa_feat",
                    help="A:B[,A:B…] 짝 판정 파일 compare_<A>_vs_<B> (둘 다 있을 때만; 빈 값 = 안 함)")
    ap.add_argument("--pairs", default="", help="추가 짝 A:B[,A:B…] → compare_<A>_vs_<B> + seed_table (arm × FT seed); 없으면 옛 출력 그대로")
    ap.add_argument("--seed_ids", action="append", default=[], help="<FT arm>=0,1,… (--arm 을 준 순서; FT seed 가 여럿이거나 --pairs 를 쓸 때 arm 마다)")
    ap.add_argument("--expect_n", type=int, default=0, help="생성 manifest 의 영상 수가 이 수가 아니면 멈춤 (0 = 검사 안 함)")
    ap.add_argument("--note", default="", help="표 아래에 한 줄 덧붙임 (예: SEL_SEED)")
    ap.add_argument("--verdict", type=int, default=1, choices=[0, 1], help="0 = 판정 글 대신 '기능 확인, 판정 없음' (online 기능 확인)")
    ap.add_argument("--n_boot", type=int, default=10000); ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out_dir", required=True)
    a = ap.parse_args(argv)
    if a.n_boot < (MIN_BOOT_VERDICT if a.verdict else 1):
        raise SystemExit(f"[motive.table] --n_boot {a.n_boot}: 판정 글을 내려면 ≥ {MIN_BOOT_VERDICT} (--verdict 0 이면 ≥ 1)")
    arms = {}
    for spec in a.arm:
        name, src = parse_arm(spec)
        if src in arms.get(name, []):
            raise SystemExit(f"[motive.table] arm {name} 에 같은 파일 묶음이 두 번")
        arms.setdefault(name, []).append(src)
    if len(arms[a.base] if a.base in arms else []) > 1:
        raise SystemExit(f"[motive.table] base {a.base} 는 하나만 (학습 없음)")
    from utils_local.motive.outpath import check_out
    check_out(a.out_dir, "motive.table")                               # 출력은 ROOT/workdir·ckpt 아래만 (Codex r4)
    pairs = [tuple(x.split(":")) for x in a.pairs.split(",") if x]
    for pr in pairs:
        if len(pr) != 2 or any(x not in arms for x in pr) or pr[0] == pr[1]:
            raise SystemExit(f"[motive.table] --pairs {':'.join(pr)}: 서로 다른 두 arm 이 --arm 에 있어야 함 ({list(arms)})")
    sid = check_seed_ids(a.seed_ids, arms, a.base, pairs)
    res = build(arms, a.base, a.n_boot, a.seed, tuple(x for x in a.ours.split(",") if x))
    nv = len(next(iter(res["vals"][a.base].values())))                  # build 가 모든 arm·원천의 영상 집합 = base manifest 임을 확인함
    if a.expect_n and nv != a.expect_n:
        raise SystemExit(f"[motive.table] 생성 manifest 영상 {nv} 개 ≠ --expect_n {a.expect_n} (EVAL_SET 과 다름)")
    os.makedirs(a.out_dir, exist_ok=True)
    vals, mats = res.pop("vals"), res.pop("mats")
    md, aux = to_md(res), to_aux_md(res)
    if a.note:
        res["note"] = a.note; md += a.note + "\n"
    write(os.path.join(a.out_dir, "table.json"), json.dumps({k: v for k, v in res.items()}, indent=1, ensure_ascii=False))
    write(os.path.join(a.out_dir, "table.md"), md)
    write(os.path.join(a.out_dir, "aux_table.json"), json.dumps({"base": res["base"], "arms": {n: {k: v for k, v in r.items() if k.split("_")[0] in ("vp2", "dd", "pgb", "display", "group")}
                                                                     for n, r in res["arms"].items()}}, indent=1, ensure_ascii=False))
    write(os.path.join(a.out_dir, "aux_table.md"), aux)
    print(md, end=""); print(aux, end="")
    res["vals"], res["mats"] = vals, mats
    judge = bool(a.verdict)
    ca_all, md_all = compare_all(res, a.n_boot, a.seed, judge)
    write(os.path.join(a.out_dir, "compare.json"), json.dumps(ca_all, indent=1, ensure_ascii=False))
    write(os.path.join(a.out_dir, "compare.md"), md_all)
    for pair in [x for x in a.compare.split(",") if x]:
        ca, _, cb = pair.partition(":")
        if ca in arms and cb in arms:
            out, cmd = compare(res, ca, cb, a.n_boot, a.seed, judge)
            write(os.path.join(a.out_dir, f"compare_{ca}_vs_{cb}.json"), json.dumps(out, indent=1, ensure_ascii=False))
            write(os.path.join(a.out_dir, f"compare_{ca}_vs_{cb}.md"), cmd)
            print(cmd, end="")
        else:
            print(f"[motive.table] compare {pair}: arm 이 없어 건너뜀", flush=True)
    if pairs:
        sj, smd = seed_table(res, pairs, sid)
        smd += "\n" + seed_note(res) + "\n" + (a.note + "\n" if a.note else "")
        write(os.path.join(a.out_dir, "seed_table.json"), json.dumps(dict(sj, note=a.note), indent=1, ensure_ascii=False))
        write(os.path.join(a.out_dir, "seed_table.md"), smd)
        print(smd, end="")
        for ca, cb in pairs:
            out, cmd = compare(res, ca, cb, a.n_boot, a.seed, judge)
            tail = "\n" + seed_note(res) + "\n" + (a.note + "\n" if a.note else "")
            write(os.path.join(a.out_dir, f"compare_{ca}_vs_{cb}.json"), json.dumps(dict(out, note=a.note, seed_ids={k: sid[k] for k in (ca, cb) if k in sid}), indent=1, ensure_ascii=False))
            write(os.path.join(a.out_dir, f"compare_{ca}_vs_{cb}.md"), cmd + tail)
            print(cmd + tail, end="")
    print(f"[Done] motive table -> {a.out_dir}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
