"""B21: VJS 와 VideoPhy PC·WMReward 상관 (검증 실험). B20 의 영상 (같은 prompt × 여러 seed) 에서 정확 VJS 순위가 VideoPhy PC (B8 평가기)·
WMReward reward (공식 scorer 의 V-JEPA 2 surprise; reward = −surprise) 와 같은 쪽을 가리키는가. CPU 만, 매번 입력에서 다시 계산.

  python -m utils_local.physical_aware.b21_corr cands --list <record>/gen/list.csv --out <record>/wmreward/candidates.csv
  python -m utils_local.physical_aware.b21_corr corr  --ranks <eval>/vjs/<N>/b20_ranks.csv --videophy <eval>/videophy/<N>/videophy_per_video.csv \
      --wmreward <record>/wmreward/scores.jsonl --out_dir <eval>/vjs_corr/<N> [--videophy2 …] [--n_perm 10000] [--judge 0]

cands: B20 list.csv → wmreward_bon score 가 읽는 후보 표 (영상 하나 = 후보 하나, cand_k 0, cand_video = gen 폴더 기준 상대 경로).
정의 (미리 정함, run_B21.sh 머리말과 같음)
  VJS 방향: 클수록 타당 (b20_ranks.csv 의 vjs 그대로). WMReward reward = −surprise (공식 BoN 은 surprise 최소를 고름).
  Spearman ρ: (a) prompt 안 ρ 의 평균 (prompt 효과를 뺀 값; 판정에 씀), (b) 전체를 하나로 본 ρ (보조).
  순열 검정 (seed 묶음): 같은 seed 의 noise 를 모든 prompt 가 같이 쓰므로 (gen.py: seed = seed0 + k), seed 이름표 하나의 순열을 모든 prompt 에
    똑같이 적용해 VJS 를 섞고 (a) 를 다시 계산 (Codex r2). prompt 마다 seed 집합이 다르면 (평가기 결측) 순열 p 는 None. 양쪽 p = (|ρ_perm| ≥ |ρ_obs| 인 수 + 1)/(n_perm + 1),
    (a) 가 정의되지 않는 순열은 분모에서 뺌. 순열 seed 고정 (--seed).
  설정 (<out_dir>/b21_conf.json: n_perm·seed·judge·min_prompts·ranks sha) 이 이미 있고 다르면 덮어쓰지 않고 exit 2.
  상위·하위: b20 의 group top·bottom 영상의 평가기 평균 차 (상위 − 하위), 그 차의 seed 묶음 순열 p (VJS 를 같은 순열로 섞어 prompt 마다 상위·하위 k 를
    다시 고름; 판정에 씀), Mann–Whitney U (양쪽) p (영상을 독립으로 보는 참고값), prompt 별 차의 부호 수.
  평가기 결측 (VideoPhy-2 의 0 = parse 실패 포함) 은 그 영상만 뺌. prompt 안 유효 영상 < 3 이거나 한쪽 값이 모두 같으면 그 prompt 의 ρ 는 없음.
판정 (--judge 1, offline 본 실험만): 예 = VideoPhy PC 의 prompt 안 ρ 평균 > 0 이고 순열 p < 0.05 이고 상위 − 하위 PC > 0 이고 그 순열 p < 0.05.
  유효 prompt (ρ 가 있는 것) < --min_prompts 면 판단 불가. --judge 0 (online) 은 수치만 쓰고 verdict = "판정 안 함".
출력 (<out_dir>, 모두 tmp → rename): b21_corr.json (전부), b21_corr.csv (평가기 × 지표 표), b21_videos.csv (영상별 값 한 줄)
"""
import argparse
import csv
import json
import math
import os
import statistics
import sys

import numpy as np
from scipy import stats

from utils_local.physical_aware.b11_pairs import _atomic_csv, _atomic_json, read_list, read_videophy, stem

DEFINITION = ("VJS 클수록 타당, WMReward reward = −surprise; 판정 지표 = prompt 안 Spearman ρ 평균 + seed 묶음 순열 검정 (양쪽); "
              "상위−하위 = b20 group top·bottom 평균 차 + seed 묶음 순열 p (MWU 는 참고); 판정 (offline) 예 = PC ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05")
CAND_COLS = ["prompt_id", "slot_seed", "cand_k", "cand_seed", "cand_video", "prompt"]


def _f(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


# ---------------------------------------------------------------- cands
def cmd_cands(a):
    rows = list(csv.DictReader(open(a.list, newline="")))
    if not rows:
        raise SystemExit(f"[b21] {a.list} 가 비었음")
    out = [[r["prompt_id"], r["seed"], 0, r["seed"], r["video"], r.get("prompt", "")] for r in rows]
    if len({o[4] for o in out}) != len(out):
        raise SystemExit("[b21] list.csv 에 같은 video 가 두 번 있음")
    _atomic_csv(a.out, CAND_COLS, out)
    print(f"[b21] 후보 표 {len(out)} 개 → {a.out}", flush=True)
    return 0


def _sha(path):
    import hashlib
    return hashlib.sha256(open(path, "rb").read()).hexdigest()[:16]


# ---------------------------------------------------------------- 읽기
def read_ranks(path):
    out = []
    for r in csv.DictReader(open(path, newline="")):
        out.append({"video": stem(r["video"]), "prompt_id": r["prompt_id"], "seed": int(r["seed"]), "vjs": float(r["vjs"]), "group": r["group"]})
    if not out:
        raise SystemExit(f"[b21] {path} 가 비었음")
    bad = [r["video"] for r in out if not math.isfinite(r["vjs"])]
    if bad:
        raise SystemExit(f"[b21] {path} 에 유한하지 않은 vjs {len(bad)} 개 (예 {bad[0]}) → 멈춤 (Codex r4)")
    return out


def read_wmreward(path):
    """wmreward_bon score 출력 (cand_video, surprise; 끊긴 줄·유한하지 않은 값은 뺌) → {stem: reward = −surprise}."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        s = _f(r.get("surprise"))
        if s is not None:
            out[stem(r["cand_video"])] = -s
    return out


# ---------------------------------------------------------------- 통계
def within_rhos(groups):
    """groups {pid: [(seed, vjs, y)]} → {pid: ρ 또는 None}."""
    out = {}
    for pid, xy in groups.items():
        if len(xy) < 3:
            out[pid] = None; continue
        _, x, y = zip(*xy)
        if len(set(x)) < 2 or len(set(y)) < 2:
            out[pid] = None; continue
        out[pid] = float(stats.spearmanr(x, y).statistic)
    return out


def mean_rho(rhos):
    v = [r for r in rhos.values() if r is not None and math.isfinite(r)]
    return (statistics.fmean(v), len(v)) if v else (None, 0)


def seed_block_perm(groups, rng):
    """seed 이름표 하나의 순열을 모든 prompt 에 똑같이: prompt p 의 seed s 영상의 VJS ← 같은 prompt 의 seed π(s) 영상의 VJS."""
    seeds = sorted({s for xy in groups.values() for s, _, _ in xy})
    pi = dict(zip(seeds, rng.permutation(seeds).tolist()))
    out = {}
    for pid, xy in groups.items():
        vj = {s: x for s, x, _ in xy}
        out[pid] = [(s, vj[pi[s]], y) for s, _, y in xy]
    return out


def perm_test(groups, n_perm, seed):
    obs, _ = mean_rho(within_rhos(groups))
    if obs is None or n_perm <= 0:
        return obs, None
    sets = {frozenset(s for s, _, _ in xy) for xy in groups.values()}
    if len(sets) != 1:
        return obs, None      # 평가기 값이 빠진 영상 (예 VideoPhy-2 parse 실패) 으로 seed 집합이 다름 → 순열 p 없음 (그 평가기는 판단 불가)
    rng = np.random.default_rng(seed)
    hit = n_ok = 0
    for _ in range(n_perm):
        m, _ = mean_rho(within_rhos(seed_block_perm(groups, rng)))
        if m is None:
            continue
        n_ok += 1
        hit += abs(m) >= abs(obs) - 1e-12
    return obs, ((hit + 1) / (n_ok + 1) if n_ok else None)


def tb_perm_p(groups, k, obs, n_perm, seed):
    """상위−하위 차의 seed 묶음 순열 p (양쪽). groups {pid: [(seed, vjs, y)]}, k = prompt 마다 상위·하위 수.
    관측값도 순열과 같은 규칙 (평가기 값이 있는 영상 안에서 VJS 상위·하위 k) 으로 다시 셈 (Codex r4: 결측 때 규칙이 달라지지 않게); obs 인자는 쓰지 않음."""
    if k < 1 or len({frozenset(s for s, _, _ in xy) for xy in groups.values()}) != 1:
        return None
    def diff(g):
        t, b = [], []
        for xy in g.values():
            o = sorted(xy, key=lambda q: (-q[1], q[0]))
            if 2 * k > len(o):
                return None
            t += [q[2] for q in o[:k]]; b += [q[2] for q in o[-k:]]
        return statistics.fmean(t) - statistics.fmean(b)
    obs = diff(groups)
    if obs is None:
        return None
    rng = np.random.default_rng(seed)
    hit = n_ok = 0
    for _ in range(n_perm):
        d = diff(seed_block_perm(groups, rng))
        if d is None:
            continue
        n_ok += 1; hit += abs(d) >= abs(obs) - 1e-12
    return (hit + 1) / (n_ok + 1) if n_ok else None


def analyse(ranks, score, n_perm, seed):
    """score {stem: 평가기 값} → 평가기 하나의 지표 dict."""
    rows = [r for r in ranks if score.get(r["video"]) is not None]
    groups = {}
    for r in rows:
        groups.setdefault(r["prompt_id"], []).append((r["seed"], r["vjs"], score[r["video"]]))
    rhos = within_rhos(groups)
    obs, p = perm_test(groups, n_perm, seed)
    pooled = None
    if len(rows) >= 3 and len({r["vjs"] for r in rows}) > 1 and len({score[r["video"]] for r in rows}) > 1:
        pooled = float(stats.spearmanr([r["vjs"] for r in rows], [score[r["video"]] for r in rows]).statistic)
    top = [score[r["video"]] for r in rows if r["group"] == "top"]
    bot = [score[r["video"]] for r in rows if r["group"] == "bottom"]
    tb = {"n_top": len(top), "n_bottom": len(bot), "mean_top": statistics.fmean(top) if top else None,
          "mean_bottom": statistics.fmean(bot) if bot else None, "diff": None, "mwu_p": None, "perm_p": None, "prompt_sign": None}
    if top and bot:
        tb["diff"] = tb["mean_top"] - tb["mean_bottom"]
        if len(set(top + bot)) > 1:
            tb["mwu_p"] = float(stats.mannwhitneyu(top, bot, alternative="two-sided").pvalue)
        sg = {"pos": 0, "neg": 0, "zero": 0}
        for pid in groups:
            t = [score[r["video"]] for r in rows if r["prompt_id"] == pid and r["group"] == "top"]
            b = [score[r["video"]] for r in rows if r["prompt_id"] == pid and r["group"] == "bottom"]
            if t and b:
                d = statistics.fmean(t) - statistics.fmean(b)
                sg["pos" if d > 0 else ("neg" if d < 0 else "zero")] += 1
        tb["prompt_sign"] = sg
        ks = {sum(1 for r in rows if r["prompt_id"] == pid and r["group"] == "top") for pid in groups}
        tb["perm_p"] = tb_perm_p(groups, ks.pop(), tb["diff"], n_perm, seed) if len(ks) == 1 else None
        if tb["perm_p"] is not None and len(rows) < len(ranks):   # Codex r1 proxy: 결측이면 순열의 관측값 (다시 고른 상위·하위) 이 보고한 차와 다를 수 있음
            tb["perm_p"] = None; tb["perm_note"] = "평가기 값이 빠진 영상이 있어 순열 p 를 쓰지 않음 (보고한 차와 같은 선별을 보장할 수 없음)"
    return {"n_videos": len(rows), "n_missing": len(ranks) - len(rows), "rho_within_mean": obs, "rho_within_perm_p": p,
            "n_prompts_rho": mean_rho(rhos)[1], "rho_within": rhos, "rho_pooled": pooled, "top_bottom": tb}


def verdict(ev, judge, min_prompts):
    if not judge:
        return {"verdict": "판정 안 함", "reason": "online 은 code 확인용 (판정은 offline 본 실험)"}
    pc = ev.get("videophy_pc")
    if not pc or pc["n_prompts_rho"] < min_prompts:
        return {"verdict": "판단 불가", "reason": f"유효 prompt {pc['n_prompts_rho'] if pc else 0} < {min_prompts}"}
    if pc["rho_within_perm_p"] is None or pc["top_bottom"]["perm_p"] is None:
        return {"verdict": "판단 불가", "reason": "순열 검정을 계산할 수 없음 (평가기 결측으로 seed 집합이 다름 등)"}
    tb = pc["top_bottom"]
    ok = (pc["rho_within_mean"] is not None and pc["rho_within_mean"] > 0 and pc["rho_within_perm_p"] is not None
          and pc["rho_within_perm_p"] < 0.05 and tb["diff"] is not None and tb["diff"] > 0 and tb["perm_p"] < 0.05)
    return {"verdict": "예" if ok else "아니오",
            "reason": (f"PC ρ 평균 {pc['rho_within_mean']}, 순열 p {pc['rho_within_perm_p']}, 상위−하위 {tb['diff']} (순열 p {tb['perm_p']}, MWU p 참고 {tb['mwu_p']})")}


def cmd_corr(a):
    ranks = read_ranks(a.ranks)
    names = [s for s, _, _, _ in read_list(a.list)] if a.list else None
    if names is not None and sorted(names) != sorted(r["video"] for r in ranks):
        raise SystemExit("[b21] b20_ranks.csv 의 영상이 list.csv 와 다름 (B20 을 같은 설정으로 다시)")
    ev = {}
    vp = read_videophy(a.videophy)
    ev["videophy_pc"] = analyse(ranks, {k: v["pc"] for k, v in vp.items()}, a.n_perm, a.seed)
    ev["videophy_sa"] = analyse(ranks, {k: v["sa"] for k, v in vp.items()}, a.n_perm, a.seed)
    if a.videophy2:
        vp2 = read_videophy(a.videophy2, zero_missing=True)
        ev["videophy2_pc"] = analyse(ranks, {k: v["pc"] for k, v in vp2.items()}, a.n_perm, a.seed)
    wm = read_wmreward(a.wmreward)
    if a.wmreward:
        ev["wmreward"] = analyse(ranks, wm, a.n_perm, a.seed)
    miss = {k: v["n_missing"] for k, v in ev.items() if v["n_missing"] and k != "videophy2_pc"}   # VideoPhy-2 의 0 (parse 실패) 은 결측으로 둠
    if miss and a.require_all:
        print(f"[b21] 평가기 값이 빠진 영상: {miss} → 표를 쓰지 않음 (앞 단계를 같은 명령으로 이어서)", flush=True)
        return 3
    os.makedirs(a.out_dir, exist_ok=True)
    fs = lambda p: _sha(p) if p and os.path.exists(p) else None
    conf = {"n_perm": a.n_perm, "seed": a.seed, "judge": a.judge, "min_prompts": a.min_prompts, "require_all": a.require_all, "ranks_sha": _sha(a.ranks),
            "videophy_sha": fs(a.videophy), "videophy2_sha": fs(a.videophy2), "wmreward_sha": fs(a.wmreward),
            "wmreward_cond_sha": fs(os.path.join(os.path.dirname(a.wmreward), "condition.json")) if a.wmreward else None}
    cp = os.path.join(a.out_dir, "b21_conf.json")
    if os.path.exists(cp) and json.load(open(cp)) != conf:
        print(f"[b21] {cp} 의 설정이 지금과 다름 → 덮어쓰지 않음 ({json.load(open(cp))} vs {conf})", flush=True); return 2
    _atomic_json(cp, conf)
    res = {"definition": DEFINITION, "n_perm": a.n_perm, "seed": a.seed, "evaluators": ev,
           "verdict": verdict(ev, a.judge, a.min_prompts), "inputs": {"ranks": a.ranks, "videophy": a.videophy, "videophy2": a.videophy2,
                                                                      "wmreward": a.wmreward}}
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_json(os.path.join(a.out_dir, "b21_corr.json"), res)
    cols = ["evaluator", "n_videos", "n_missing", "rho_within_mean", "rho_within_perm_p", "n_prompts_rho", "rho_pooled",
            "mean_top", "mean_bottom", "top_minus_bottom", "mwu_p"]
    _atomic_csv(os.path.join(a.out_dir, "b21_corr.csv"), cols,
                [[k, v["n_videos"], v["n_missing"], v["rho_within_mean"], v["rho_within_perm_p"], v["n_prompts_rho"], v["rho_pooled"],
                  v["top_bottom"]["mean_top"], v["top_bottom"]["mean_bottom"], v["top_bottom"]["diff"], v["top_bottom"]["mwu_p"]]
                 for k, v in ev.items()])
    vcols = ["prompt_id", "seed", "video", "vjs", "group", "videophy_pc", "videophy_sa", "videophy2_pc", "wmreward"]
    vp2 = read_videophy(a.videophy2, zero_missing=True) if a.videophy2 else {}
    _atomic_csv(os.path.join(a.out_dir, "b21_videos.csv"), vcols,
                [[r["prompt_id"], r["seed"], r["video"], r["vjs"], r["group"], vp.get(r["video"], {}).get("pc"), vp.get(r["video"], {}).get("sa"),
                  vp2.get(r["video"], {}).get("pc"), wm.get(r["video"])] for r in ranks])
    print(f"[b21] {res['verdict']['verdict']}: {res['verdict']['reason']} → {a.out_dir}/b21_corr.json", flush=True)
    return 0


def prompt_k(ranks):
    """prompt 마다 full VJS 순위의 상위 수 k (원래 목록 기준)."""
    k_of = {}
    for r in ranks:
        k_of.setdefault(r["prompt_id"], 0)
        k_of[r["prompt_id"]] += r["group"] == "top"
    return k_of


def proxy_ranks(ranks, score, k_of=None):
    """proxy 값 {stem: 값} 으로 prompt 안 상위·하위를 다시 고른 rank 행 (k = 원래 full VJS 순위의 prompt 당 상위 수, k_of 로 넘김; 값이 없는 영상은 뺌).
    같은 값은 seed 오름차순 (b20_rank 과 같은 규칙). 남은 영상이 2k 보다 적은 prompt 는 상위·하위를 고르지 않음 (모두 middle; Codex r3)."""
    if k_of is None:
        k_of = prompt_k(ranks)
    out, by = [], {}
    for r in ranks:
        if score.get(r["video"]) is not None:
            by.setdefault(r["prompt_id"], []).append(dict(r, vjs=score[r["video"]]))
    for pid, rows in by.items():
        k = k_of.get(pid, 0)
        o = sorted(rows, key=lambda q: (-q["vjs"], q["seed"]))
        short = 2 * k > len(o)
        for i, q in enumerate(o):
            q["group"] = "middle" if short else ("top" if i < k else ("bottom" if i >= len(o) - k else "middle"))
        out += o
    return out


def cmd_proxy(a):
    """GT [보조] 기존 metric 과의 상관: proxy 후보 (full VJS, WMReward) 마다 prompt 안 상위·하위 (thre = B20 의 k / seed 수) 를 골라
    VideoPhy PC 와 비교 (prompt 안 Spearman 평균·seed 묶음 순열 p, 상위 − 하위 PC 차·순열 p). WMReward reward = −surprise (scorer 는 wmreward_bon 의 설정)."""
    ranks = read_ranks(a.ranks)
    vp = read_videophy(a.videophy)
    pc = {k: v["pc"] for k, v in vp.items()}
    wm = read_wmreward(a.wmreward)
    if a.require_all and (any(r["video"] not in wm for r in ranks) or any(pc.get(r["video"]) is None for r in ranks)):
        print("[b21 proxy] WMReward·PC 값이 빠진 영상이 있음 → 표를 쓰지 않음 (앞 단계를 같은 명령으로 이어서)", flush=True); return 3
    os.makedirs(a.out_dir, exist_ok=True)
    fs = lambda q: _sha(q) if q and os.path.exists(q) else None
    conf = {"n_perm": a.n_perm, "seed": a.seed, "ranks_sha": _sha(a.ranks), "videophy_sha": fs(a.videophy), "wmreward_sha": fs(a.wmreward),
            "wmreward_cond_sha": fs(os.path.join(os.path.dirname(a.wmreward), "condition.json")) if a.wmreward else None}
    cp = os.path.join(a.out_dir, "proxy_conf.json")
    if os.path.exists(cp) and json.load(open(cp)) != conf:
        print(f"[b21 proxy] {cp} 의 설정이 지금과 다름 → 덮어쓰지 않음", flush=True); return 2
    _atomic_json(cp, conf)
    # Codex r2 (terra): 두 proxy 를 같은 영상 집단 (PC·WMReward 가 모두 있는 영상) 에서 비교하고, 빠진 수는 원래 목록 기준으로 남김
    common = [r for r in ranks if r["video"] in wm and pc.get(r["video"]) is not None]
    n_drop = len(ranks) - len(common)
    k_of = prompt_k(ranks)                                   # 원래 목록의 prompt 별 k 를 그대로 (Codex r3)
    left = {}
    for r in common:
        left[r["prompt_id"]] = left.get(r["prompt_id"], 0) + 1
    short = sorted(p for p, k in k_of.items() if 2 * k > left.get(p, 0))
    vjs_rows = ranks if n_drop == 0 else proxy_ranks(common, {r["video"]: r["vjs"] for r in common}, k_of)
    sel = {"full_vjs": vjs_rows, "wmreward": proxy_ranks(common, wm, k_of)}
    ev = {k: analyse(rs, pc, a.n_perm, a.seed) for k, rs in sel.items()}
    for k, v in ev.items():
        v["n_listed"] = len(ranks); v["n_missing"] = n_drop; v["prompts_too_few_for_k"] = short
        top = [pc[r["video"]] for r in sel[k] if r["group"] == "top" and pc.get(r["video"]) is not None]
        bot = [pc[r["video"]] for r in sel[k] if r["group"] == "bottom" and pc.get(r["video"]) is not None]
        # VideoPhy 공식 PC 집계 = 원점수 ≥ 0.5 인 영상 비율; 상관·평균은 VideoCon-Physics 원점수 (0–1)
        v["top_bottom"]["top_pc_rate"] = (sum(x >= 0.5 for x in top) / len(top)) if top else None
        v["top_bottom"]["bottom_pc_rate"] = (sum(x >= 0.5 for x in bot) / len(bot)) if bot else None
    _atomic_json(os.path.join(a.out_dir, "proxy_pc.json"), {"definition": cmd_proxy.__doc__, "metric": "videophy_pc",
                 "metric_note": "mean_*_pc·ρ = VideoCon-Physics PC 원점수 (0–1); *_pc_rate = 원점수 ≥ 0.5 비율 (VideoPhy 논문의 PC 집계)", "proxies": ev})
    cols = ["proxy", "n_videos", "n_missing", "mean_top_pc", "mean_bottom_pc", "top_minus_bottom", "tb_perm_p", "mwu_p", "top_pc_rate", "bottom_pc_rate",
            "rho_within_mean", "rho_within_perm_p", "n_prompts_rho"]
    _atomic_csv(os.path.join(a.out_dir, "proxy_pc.csv"), cols,
                [[k, v["n_videos"], v["n_missing"], v["top_bottom"]["mean_top"], v["top_bottom"]["mean_bottom"], v["top_bottom"]["diff"], v["top_bottom"]["perm_p"],
                  v["top_bottom"]["mwu_p"], v["top_bottom"]["top_pc_rate"], v["top_bottom"]["bottom_pc_rate"],
                  v["rho_within_mean"], v["rho_within_perm_p"], v["n_prompts_rho"]] for k, v in ev.items()])
    print(f"[b21 proxy] 표 → {a.out_dir}/proxy_pc.csv", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("cands"); s.add_argument("--list", required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("corr")
    s.add_argument("--ranks", required=True); s.add_argument("--list", default="", help="B20 list.csv (영상 목록이 같은지 확인)")
    s.add_argument("--videophy", required=True); s.add_argument("--videophy2", default=""); s.add_argument("--wmreward", default="")
    s.add_argument("--out_dir", required=True); s.add_argument("--n_perm", type=int, default=10000); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--judge", type=int, default=0, choices=[0, 1]); s.add_argument("--min_prompts", type=int, default=5)
    s.add_argument("--require_all", type=int, default=1, choices=[0, 1], help="1 = 평가기 값이 하나라도 빠지면 쓰지 않고 exit 3")
    s = sub.add_parser("proxy", help="proxy 후보 (full VJS, WMReward) 마다 상위·하위 → VideoPhy PC (GT [보조] 기존 metric 과의 상관)")
    s.add_argument("--ranks", required=True); s.add_argument("--videophy", required=True); s.add_argument("--wmreward", required=True)
    s.add_argument("--out_dir", required=True); s.add_argument("--n_perm", type=int, default=10000); s.add_argument("--seed", type=int, default=0)
    s.add_argument("--require_all", type=int, default=1, choices=[0, 1])
    a = ap.parse_args(argv)
    if a.cmd == "proxy" and a.n_perm < 1:
        raise SystemExit("[b21 proxy] --n_perm 은 1 이상")
    if a.cmd == "proxy":
        return cmd_proxy(a)
    if a.cmd == "corr" and (a.n_perm < 1 or a.min_prompts < 1):
        raise SystemExit("[b21] --n_perm·--min_prompts 는 1 이상")
    return cmd_cands(a) if a.cmd == "cands" else cmd_corr(a)


if __name__ == "__main__":
    sys.exit(main())
