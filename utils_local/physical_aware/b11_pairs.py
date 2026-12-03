"""B11: VJS 짝 판정 타당성 (생성 영상). 같은 prompt 로 만든 영상끼리 Full VJS 가 높은 쪽이 평가기 (VideoPhy PC; 보조 VideoPhy-2 PC) 에서도
높은가 (VJS-DPO 의 짝 판정기 전제 확인, research_log/physical_aware/IDEAS_LATER.md I1).

  python -m utils_local.physical_aware.b11_pairs select --src videophy.txt --n 20 --out record/prompts.csv
  python -m utils_local.physical_aware.b11_pairs part1  --list record/orig/gen/list.csv --vjs record/orig/vjs \
      --videophy eval/orig/videophy_per_video.csv [--videophy2 eval/orig/videophy2_per_video.csv] --metrics eval/orig/metrics.jsonl --out_dir eval
  python -m utils_local.physical_aware.b11_pairs part2  --orig_vjs record/orig/vjs --orig_videophy eval/orig/videophy_per_video.csv \
      --types reverse,freeze,teleport,vanish --record_dir record --eval_dir eval --out_dir eval
  python -m utils_local.physical_aware.b11_pairs report --eval_dir eval [--min_pairs 30]

정의 (미리 정함, run_B11.sh 머리말과 같음)
  짝: 같은 prompt 의 유효 영상 (VJS 유한·평가기 점수 유효) 끼리 C(n,2). 방향 = sign(ΔVJS)·sign(Δ평가기) (−1/0/+1).
  유효 짝 = 두 부호 모두 0 이 아닌 짝 (동점은 따로 셈, 일치율·검정에서 뺌). 일치율 = 같은 부호 / 유효 짝.
  검정: 유효 짝 전체의 이항 검정 (H0 0.5, 양쪽; 판정에 씀) + 한쪽 (greater) + prompt 안에서 VJS 를 섞는 순열 검정 (짝이 독립이 아님을 반영,
        보조) + prompt 단위 부호 검정 (prompt 별 일치율 > 0.5 대 < 0.5).
  Kendall τ-b: prompt 마다 (VJS, 평가기), 평균·중앙값·부호 검정·Wilcoxon.
  u_mag 맞춘 짝: |Δu_mag| < (위 유효 짝들의 |Δu_mag| 중앙값) 인 짝만 다시.
  top-vs-bottom (DPO 짝): prompt 마다 VJS 최고 대 최저 영상, 평가기 방향이 같으면 일치 (평가기 동점은 빼고 셈).
  VideoPhy-2 점수 0 = 공식 inference 가 출력을 못 읽은 값 (videophy_eval parse_fail) → 여기서는 결측으로 뺌 (짝 방향을 만들 수 없음).
  VJS 방향: --vjs_sign 1 = 클수록 물리적으로 타당 (가설의 방향).
판정 (report): 유효 짝 (VideoPhy PC) < --min_pairs → 판단 불가; 일치율 ≥ 0.6 이고 이항 p (양쪽) < 0.05 이고 top-vs-bottom 일치율 ≥ 0.6 → 예; 아니면 아니오.
  Part 2 (합성 위반: 원본 VJS > 위반 VJS 비율, type 별) 는 보조 (판정에 쓰지 않음).
출력은 모두 tmp → rename (끊겨도 반쯤 쓴 파일이 남지 않음). CPU 만, 매번 입력에서 다시 계산 (같은 명령 → 같은 결과).
"""
import argparse
import csv
import json
import math
import os
import sys
from itertools import combinations

import numpy as np
from scipy import stats

DEFINITION = ("짝 = 같은 prompt 의 유효 영상 C(n,2); 방향 sign(ΔVJS)·sign(ΔPC); 동점 (어느 한쪽 0) 은 빼고 셈; 일치율 = 같은 부호/유효 짝; "
              "판정 예 = VideoPhy PC 일치율 ≥ 0.6, 이항 p (양쪽, H0 0.5) < 0.05, top-vs-bottom VJS 짝 일치율 ≥ 0.6; 유효 짝 < min_pairs 면 판단 불가; "
              "Part 2 (합성 위반) 는 보조")


# ---------------------------------------------------------------- 입출력
def _atomic_write(path, text):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        f.write(text)
    os.replace(tmp, path)


def _atomic_json(path, obj):
    _atomic_write(path, json.dumps(obj, ensure_ascii=False, indent=1, allow_nan=False, default=_jsonable) + "\n")


def _jsonable(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    raise TypeError(type(x))


def _atomic_csv(path, header, rows):
    import io
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(header)
    for r in rows:
        w.writerow(["" if v is None else v for v in r])
    _atomic_write(path, buf.getvalue())


def stem(v):
    """'videos/p00_s0.mp4' · 'p00_s0.mp4' · 'p00_s0' → 'p00_s0' (VJS·VideoPhy·지표가 쓰는 id 를 하나로)."""
    b = os.path.basename(str(v))
    return b[:-4] if b.lower().endswith(".mp4") else b


def _finite(x):
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def read_vjs(d):
    """measure.py 출력 폴더 (scores.jsonl; shard 가 있으면 scores_s*.jsonl 도) → {stem: score}. 끊긴 마지막 줄·null 은 뺌, 같은 id 는 마지막 유효 값."""
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if fn.startswith("scores") and fn.endswith(".jsonl"):
            for line in open(os.path.join(d, fn)):
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                s = _finite(r.get("score"))
                if s is not None:
                    out[stem(r["id"])] = s
    return out


def read_videophy(path, zero_missing=False):
    """videophy_eval 의 <bench>_per_video.csv (video, caption, sa, pc) → {stem: {"sa":, "pc":}} (유효하지 않으면 None).
    zero_missing: VideoPhy-2 의 0 (공식 parse 실패 기본값) 을 결측으로."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for r in csv.DictReader(open(path, newline="")):
        d = {}
        for k in ("sa", "pc"):
            x = _finite(r.get(k))
            d[k] = None if (x is None or (zero_missing and x == 0)) else x
        out[stem(r["video"])] = d
    return out


def read_metrics(path):
    """b5_metrics jsonl → {stem: u_mag}."""
    out = {}
    if not path or not os.path.exists(path):
        return out
    for line in open(path):
        try:
            r = json.loads(line)
        except json.JSONDecodeError:
            continue
        u = _finite(r.get("u_mag"))
        if u is not None:
            out[stem(r["id"])] = u
    return out


def read_list(path):
    """gen.py list.csv → [(stem, prompt_id, seed, prompt)]."""
    return [(stem(r["video"]), r["prompt_id"], int(r["seed"]), r.get("prompt", "")) for r in csv.DictReader(open(path, newline=""))]


# ---------------------------------------------------------------- prompt 고르기
def select_prompts(lines, n):
    """한 줄 하나 prompt 목록 (빈 줄·# 무시) 에서 고르게 n 개: index round(i·N/n), i = 0..n−1 → [(id, prompt, index)] (id = vp<index:03d>)."""
    lines = [l.strip() for l in lines if l.strip() and not l.strip().startswith("#")]
    N = len(lines)
    if n <= 0 or n > N:
        raise ValueError(f"n={n} 이 prompt 수 {N} 의 범위 밖")
    idx = sorted({int(round(i * N / n)) % N for i in range(n)})
    if len(idx) != n:
        raise ValueError("index 가 겹침")
    return [(f"vp{i:03d}", lines[i], i) for i in idx]


# ---------------------------------------------------------------- 통계
def sgn(x, tol=0.0):
    return 0 if abs(x) <= tol else (1 if x > 0 else -1)


def binom_p(k, n, alternative="two-sided"):
    return float(stats.binomtest(k, n, 0.5, alternative=alternative).pvalue) if n > 0 else None


def build_pairs(videos, ev_key, vjs_sign=1):
    """videos: [{stem, prompt_id, vjs, <ev_key>, u_mag}] → 같은 prompt 의 모든 짝 (VJS·평가기 둘 다 유한한 영상만).
    각 짝: prompt_id, a, b, d_vjs (vjs_sign 곱), d_ev, s_vjs, s_ev, d_umag (없으면 None), agree (유효할 때 True/False, 동점이면 None)."""
    by = {}
    for v in videos:
        if v.get("vjs") is not None and v.get(ev_key) is not None:
            by.setdefault(v["prompt_id"], []).append(v)
    out = []
    for pid in sorted(by):
        vs = sorted(by[pid], key=lambda v: v["stem"])
        for a, b in combinations(vs, 2):
            dv = vjs_sign * (a["vjs"] - b["vjs"]); de = a[ev_key] - b[ev_key]
            sv, se = sgn(dv), sgn(de)
            du = (a["u_mag"] - b["u_mag"]) if (a.get("u_mag") is not None and b.get("u_mag") is not None) else None
            out.append({"prompt_id": pid, "a": a["stem"], "b": b["stem"], "d_vjs": dv, "d_ev": de, "s_vjs": sv, "s_ev": se,
                        "d_umag": du, "agree": (None if sv == 0 or se == 0 else sv == se)})
    return out


def agreement(pairs):
    """유효 짝 (두 부호 모두 0 아님) 의 일치율·이항 검정, 동점 수."""
    valid = [p for p in pairs if p["agree"] is not None]
    k = sum(p["agree"] for p in valid); n = len(valid)
    return {"n_pairs": len(pairs), "n_valid": n, "n_tie_vjs": sum(p["s_vjs"] == 0 for p in pairs),
            "n_tie_eval": sum(p["s_ev"] == 0 and p["s_vjs"] != 0 for p in pairs), "agree": k,
            "rate": (k / n) if n else None, "binom_p": binom_p(k, n), "binom_p_greater": binom_p(k, n, "greater")}


def prompt_level(pairs):
    """prompt 마다 일치율 → > 0.5 인 prompt 대 < 0.5 인 prompt 의 부호 검정 (짝이 독립이 아님을 피하는 보수적 검정)."""
    by = {}
    for p in pairs:
        if p["agree"] is not None:
            by.setdefault(p["prompt_id"], []).append(p["agree"])
    rates = {k: sum(v) / len(v) for k, v in by.items()}
    pos = sum(r > 0.5 for r in rates.values()); neg = sum(r < 0.5 for r in rates.values())
    return {"n_prompts": len(rates), "mean_rate": (float(np.mean(list(rates.values()))) if rates else None),
            "n_above": pos, "n_below": neg, "n_half": len(rates) - pos - neg, "sign_p": binom_p(pos, pos + neg)}


def permutation_p(videos, ev_key, vjs_sign=1, n_perm=10000, seed=0):
    """prompt 안에서 VJS 값을 섞어 (평가기 값·짝 구조는 그대로) 유효 짝 일치율의 영가설 분포 → p (한쪽 greater, 양쪽 = |rate − 0.5| 기준).
    섞은 뒤 유효 짝이 0 이면 그 회는 0.5 로."""
    by = {}
    for v in videos:
        if v.get("vjs") is not None and v.get(ev_key) is not None:
            by.setdefault(v["prompt_id"], []).append((v["vjs"] * vjs_sign, v[ev_key]))
    groups = [(np.array([x for x, _ in g]), np.array([y for _, y in g])) for g in by.values() if len(g) >= 2]
    if not groups:
        return {"perm_p_greater": None, "perm_p_two": None, "n_perm": 0}
    iu = [np.triu_indices(len(x), 1) for x, _ in groups]

    def rate(xs):
        k = n = 0
        for (x, y), (i, j), xx in zip(groups, iu, xs):
            sv = np.sign(xx[i] - xx[j]); se = np.sign(y[i] - y[j]); m = (sv != 0) & (se != 0)
            k += int((sv[m] == se[m]).sum()); n += int(m.sum())
        return k / n if n else 0.5
    obs = rate([x for x, _ in groups])
    rng = np.random.default_rng(seed)
    null = np.array([rate([rng.permutation(x) for x, _ in groups]) for _ in range(n_perm)])
    return {"perm_p_greater": float((1 + (null >= obs - 1e-12).sum()) / (1 + n_perm)),
            "perm_p_two": float((1 + (np.abs(null - 0.5) >= abs(obs - 0.5) - 1e-12).sum()) / (1 + n_perm)), "n_perm": n_perm}


def kendall_by_prompt(videos, ev_key, vjs_sign=1):
    """prompt 마다 Kendall τ-b (VJS, 평가기); 정의되지 않으면 (값이 하나뿐·모두 같음) 뺌."""
    by = {}
    for v in videos:
        if v.get("vjs") is not None and v.get(ev_key) is not None:
            by.setdefault(v["prompt_id"], []).append((vjs_sign * v["vjs"], v[ev_key]))
    taus = {}
    for pid, g in sorted(by.items()):
        if len(g) < 2:
            continue
        t = stats.kendalltau([x for x, _ in g], [y for _, y in g]).statistic
        if t is not None and math.isfinite(t):
            taus[pid] = float(t)
    vals = list(taus.values()); pos = sum(t > 0 for t in vals); neg = sum(t < 0 for t in vals)
    nz = [t for t in vals if t != 0]
    wil = float(stats.wilcoxon(nz).pvalue) if len(nz) >= 2 else None
    return {"n_prompts": len(vals), "mean": (float(np.mean(vals)) if vals else None), "median": (float(np.median(vals)) if vals else None),
            "n_pos": pos, "n_neg": neg, "sign_p": binom_p(pos, pos + neg), "wilcoxon_p": wil, "by_prompt": taus}


def umag_matched(pairs):
    """유효 짝 가운데 |Δu_mag| 가 있는 짝의 중앙값 미만인 짝만 → agreement. 중앙값도 적음."""
    cand = [p for p in pairs if p["agree"] is not None and p["d_umag"] is not None]
    if not cand:
        return {"threshold": None, **agreement([])}
    thr = float(np.median([abs(p["d_umag"]) for p in cand]))
    sel = [p for p in cand if abs(p["d_umag"]) < thr]
    return {"threshold": thr, "n_candidates": len(cand), **agreement(sel)}


def top_bottom(videos, ev_key, vjs_sign=1):
    """prompt 마다 VJS 최고 대 최저 (유효 영상 ≥ 2) 의 평가기 방향. 평가기 동점은 빼고 셈."""
    by = {}
    for v in videos:
        if v.get("vjs") is not None and v.get(ev_key) is not None:
            by.setdefault(v["prompt_id"], []).append(v)
    rows = []
    for pid, g in sorted(by.items()):
        if len(g) < 2:
            continue
        g = sorted(g, key=lambda v: (vjs_sign * v["vjs"], v["stem"]))
        lo, hi = g[0], g[-1]
        if vjs_sign * (hi["vjs"] - lo["vjs"]) == 0:
            continue
        d = hi[ev_key] - lo[ev_key]
        rows.append({"prompt_id": pid, "top": hi["stem"], "bottom": lo["stem"], "d_vjs": vjs_sign * (hi["vjs"] - lo["vjs"]), "d_ev": d,
                     "agree": (None if d == 0 else d > 0)})
    valid = [r for r in rows if r["agree"] is not None]
    k = sum(r["agree"] for r in valid); n = len(valid)
    return {"n_prompts": len(rows), "n_valid": n, "n_tie_eval": len(rows) - n, "agree": k, "rate": (k / n) if n else None,
            "binom_p": binom_p(k, n), "binom_p_greater": binom_p(k, n, "greater"), "rows": rows}


def evaluate(videos, ev_key, vjs_sign=1, n_perm=10000, seed=0):
    pairs = build_pairs(videos, ev_key, vjs_sign)
    return pairs, {"all": {**agreement(pairs), **permutation_p(videos, ev_key, vjs_sign, n_perm, seed)}, "prompt_level": prompt_level(pairs),
                   "kendall": kendall_by_prompt(videos, ev_key, vjs_sign), "umag_matched": umag_matched(pairs),
                   "top_bottom": top_bottom(videos, ev_key, vjs_sign)}


def verdict(res, min_pairs=30, rate_min=0.6, p_max=0.05):
    """res = evaluate(...)[1] (VideoPhy PC). → (판정, 이유)."""
    a, tb = res["all"], res["top_bottom"]
    if a["n_valid"] < min_pairs:
        return "판단 불가", f"유효 짝 {a['n_valid']} < {min_pairs}"
    ok_rate = a["rate"] is not None and a["rate"] >= rate_min
    ok_p = a["binom_p"] is not None and a["binom_p"] < p_max
    ok_tb = tb["rate"] is not None and tb["rate"] >= rate_min
    why = (f"짝 일치율 {a['rate']:.3f} ({a['agree']}/{a['n_valid']}, 기준 ≥ {rate_min}) {'충족' if ok_rate else '미달'}, "
           f"이항 p {a['binom_p']:.3g} ({'<' if ok_p else '≥'} {p_max}), top-vs-bottom "
           + (f"{tb['rate']:.3f} ({tb['agree']}/{tb['n_valid']})" if tb["rate"] is not None else "n/a") + f" {'충족' if ok_tb else '미달'}")
    pp = a.get("perm_p_two")
    if pp is not None:  # 판정은 사용자가 정한 이항 기준 그대로; 같은 영상을 나누는 짝의 의존을 반영한 순열 p 를 함께 적음 (Codex r1)
        why += f"; 참고 순열 p (prompt 안 VJS 섞기, 양쪽) {pp:.3g}" + (" — 이항은 짝 독립 가정이라 유의성이 과대일 수 있음" if (ok_p and pp >= p_max) else "")
    return ("예" if (ok_rate and ok_p and ok_tb) else "아니오"), why


# ---------------------------------------------------------------- 단계
def load_videos(a):
    vjs = read_vjs(a.vjs); vp = read_videophy(a.videophy); vp2 = read_videophy(a.videophy2, zero_missing=True); um = read_metrics(a.metrics)
    vids = []
    for s, pid, seed, prompt in read_list(a.list):
        vids.append({"stem": s, "prompt_id": pid, "seed": seed, "vjs": vjs.get(s), "vp_pc": vp.get(s, {}).get("pc"), "vp_sa": vp.get(s, {}).get("sa"),
                     "vp2_pc": vp2.get(s, {}).get("pc"), "vp2_sa": vp2.get(s, {}).get("sa"), "u_mag": um.get(s)})
    return vids


EVALS = (("videophy_pc", "vp_pc"), ("videophy2_pc", "vp2_pc"), ("videophy_sa", "vp_sa"), ("u_mag", "u_mag"))


def cmd_part1(a):
    vids = load_videos(a)
    if not vids:
        raise SystemExit("[b11] list 가 비었음")
    res = {"definition": DEFINITION, "vjs_sign": a.vjs_sign, "n_videos": len(vids), "n_prompts": len({v["prompt_id"] for v in vids}),
           "n_missing": {k: sum(v[k] is None for v in vids) for k in ("vjs", "vp_pc", "vp2_pc", "u_mag")}, "evaluators": {}}
    rows = []
    for name, key in EVALS:
        if all(v[key] is None for v in vids):
            continue
        pairs, r = evaluate(vids, key, a.vjs_sign, a.n_perm, a.seed)
        res["evaluators"][name] = r
        rows += [[name, p["prompt_id"], p["a"], p["b"], f"{p['d_vjs']:.6g}", f"{p['d_ev']:.6g}", p["s_vjs"], p["s_ev"],
                  ("" if p["d_umag"] is None else f"{p['d_umag']:.6g}"), ("" if p["agree"] is None else int(p["agree"]))] for p in pairs]
    if "videophy_pc" not in res["evaluators"]:
        raise SystemExit("[b11] VideoPhy PC 가 하나도 없음")
    res["note_u_mag"] = "evaluators.u_mag = VJS 방향과 움직임 크기 방향의 일치 (VJS 가 움직임을 따르는지 보는 진단, 판정에 안 씀)"
    os.makedirs(a.out_dir, exist_ok=True)
    _atomic_csv(os.path.join(a.out_dir, "B11_pairs.csv"), ["evaluator", "prompt_id", "a", "b", "d_vjs", "d_eval", "s_vjs", "s_eval", "d_umag", "agree"], rows)
    _atomic_csv(os.path.join(a.out_dir, "B11_videos.csv"), ["stem", "prompt_id", "seed", "vjs", "vp_sa", "vp_pc", "vp2_sa", "vp2_pc", "u_mag"],
                [[v[k] for k in ("stem", "prompt_id", "seed", "vjs", "vp_sa", "vp_pc", "vp2_sa", "vp2_pc", "u_mag")] for v in vids])
    _atomic_json(os.path.join(a.out_dir, "B11_part1.json"), res)
    r = res["evaluators"]["videophy_pc"]
    print(f"[b11] part1: VideoPhy PC 짝 일치 {r['all']['agree']}/{r['all']['n_valid']} (p {r['all']['binom_p']}), "
          f"top-bottom {r['top_bottom']['agree']}/{r['top_bottom']['n_valid']} → {a.out_dir}/B11_part1.json", flush=True)
    return res


def violation_stats(orig, viol, higher_is_orig=True):
    """orig, viol: {stem: 값}. 둘 다 있는 stem 마다 Δ = orig − viol. 원본이 더 높은 비율 (동점은 '높지 않음'), 부호 검정 (동점 뺌)."""
    keys = sorted(k for k in orig if k in viol)
    d = [orig[k] - viol[k] for k in keys]
    pos = sum(x > 0 for x in d); neg = sum(x < 0 for x in d)
    return {"n": len(d), "n_orig_higher": pos, "n_viol_higher": neg, "n_tie": len(d) - pos - neg,
            "rate_orig_higher": (pos / len(d)) if d else None, "sign_p": binom_p(pos, pos + neg),
            "mean_diff": (float(np.mean(d)) if d else None), "median_diff": (float(np.median(d)) if d else None)}


def cmd_part2(a):
    ov = read_vjs(a.orig_vjs); op = {k: v["pc"] for k, v in read_videophy(a.orig_videophy).items() if v["pc"] is not None}
    res = {"definition": "type 마다 같은 원본 영상의 (원본 − 위반): VJS 는 원본이 더 높은 비율 (가설: > 0.5), VideoPhy PC 도 같은 꼴. 동점은 '높지 않음', "
                         "부호 검정은 동점 뺌. 원본 = Part 1 의 같은 영상 (VJS·PC 그대로)", "types": {}}
    rows = []
    for t in [x for x in a.types.split(",") if x]:
        tv = read_vjs(os.path.join(a.record_dir, t, "vjs"))
        tp = {k: v["pc"] for k, v in read_videophy(os.path.join(a.eval_dir, t, "videophy_per_video.csv")).items() if v["pc"] is not None}
        res["types"][t] = {"vjs": violation_stats(ov, tv), "videophy_pc": violation_stats(op, tp)}
        for k in sorted(set(tv) | set(tp)):
            rows.append([t, k, ov.get(k), tv.get(k), op.get(k), tp.get(k)])
    _atomic_csv(os.path.join(a.out_dir, "B11_violations.csv"), ["type", "stem", "vjs_orig", "vjs_viol", "pc_orig", "pc_viol"], rows)
    _atomic_json(os.path.join(a.out_dir, "B11_part2.json"), res)
    for t, r in res["types"].items():
        print(f"[b11] part2 {t}: VJS 원본>위반 {r['vjs']['n_orig_higher']}/{r['vjs']['n']}, PC 원본>위반 {r['videophy_pc']['n_orig_higher']}/{r['videophy_pc']['n']}", flush=True)
    return res


def _fmt(x, nd=3):
    return "n/a" if x is None else (f"{x:.{nd}g}" if isinstance(x, float) else str(x))


def cmd_report(a):
    p1 = json.load(open(os.path.join(a.eval_dir, "B11_part1.json")))
    p2f = os.path.join(a.eval_dir, "B11_part2.json")
    p2 = json.load(open(p2f)) if os.path.exists(p2f) else None
    v, why = verdict(p1["evaluators"]["videophy_pc"], a.min_pairs)
    rows = []
    for name, r in p1["evaluators"].items():
        for part in ("all", "umag_matched", "top_bottom"):
            x = r[part]
            rows.append(["part1", name, part, x.get("n_valid"), x.get("agree"), _fmt(x.get("rate")), _fmt(x.get("binom_p")),
                         _fmt(x.get("perm_p_two")), _fmt(r["kendall"]["mean"]) if part == "all" else ""])
    if p2:
        for t, r in p2["types"].items():
            for ev in ("vjs", "videophy_pc"):
                x = r[ev]
                rows.append(["part2", ev, t, x["n"], x["n_orig_higher"], _fmt(x["rate_orig_higher"]), _fmt(x["sign_p"]), "", _fmt(x["mean_diff"])])
    _atomic_csv(os.path.join(a.eval_dir, "B11_table.csv"), ["part", "evaluator", "subset", "n", "agree_or_orig_higher", "rate", "binom_or_sign_p",
                                                             "perm_p_two", "kendall_mean_or_mean_diff"], rows)
    out = {"verdict": {"verdict": v, "reason": why, "min_pairs": a.min_pairs, "definition": DEFINITION}, "part1": p1, "part2": p2}
    _atomic_json(os.path.join(a.eval_dir, "B11_table.json"), out)
    try:
        plot(p1, p2, os.path.join(a.eval_dir, "B11.png"), a.eval_dir)
    except Exception as e:  # 그림 실패는 판정과 무관
        print(f"[b11] 그림 건너뜀: {e}", file=sys.stderr)
    print(f"[b11] 판정 {v}: {why}", flush=True)
    return out


def plot(p1, p2, path, eval_dir):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pairs = list(csv.DictReader(open(os.path.join(eval_dir, "B11_pairs.csv"))))
    fig, ax = plt.subplots(1, 3, figsize=(16, 4.6))
    pc = [p for p in pairs if p["evaluator"] == "videophy_pc"]
    pids = sorted({p["prompt_id"] for p in pc}); cmap = plt.get_cmap("tab20")
    for i, pid in enumerate(pids):
        q = [p for p in pc if p["prompt_id"] == pid]
        ax[0].scatter([float(p["d_vjs"]) for p in q], [float(p["d_eval"]) for p in q], s=14, color=cmap(i % 20))
    ax[0].axhline(0, c="k", lw=.5); ax[0].axvline(0, c="k", lw=.5)
    ax[0].set_xlabel("ΔVJS (a − b)"); ax[0].set_ylabel("ΔVideoPhy PC (a − b)"); ax[0].set_title("B11: same-prompt pairs (color = prompt)")
    names = [n for n in ("videophy_pc", "videophy2_pc", "u_mag") if n in p1["evaluators"]]
    subs = ("all", "umag_matched", "top_bottom"); w = 0.8 / len(subs)
    for j, s in enumerate(subs):
        ys = [p1["evaluators"][n][s]["rate"] or 0 for n in names]
        bars = ax[1].bar(np.arange(len(names)) + j * w, ys, w, label=s)
        for b, n in zip(bars, names):
            x = p1["evaluators"][n][s]; ax[1].text(b.get_x() + b.get_width() / 2, b.get_height() + .01, f"{x['agree']}/{x['n_valid']}", ha="center", fontsize=7)
    ax[1].axhline(.5, c="gray", ls=":"); ax[1].axhline(.6, c="r", ls="--", lw=.8)
    ax[1].set_xticks(np.arange(len(names)) + w); ax[1].set_xticklabels(names); ax[1].set_ylim(0, 1); ax[1].set_ylabel("pair direction agreement"); ax[1].legend(fontsize=7)
    ax[1].set_title("Part 1: agreement with ΔVJS")
    if p2:
        ts = list(p2["types"]); w2 = 0.38
        for j, ev in enumerate(("vjs", "videophy_pc")):
            ys = [p2["types"][t][ev]["rate_orig_higher"] or 0 for t in ts]
            bars = ax[2].bar(np.arange(len(ts)) + j * w2, ys, w2, label=ev)
            for b, t in zip(bars, ts):
                x = p2["types"][t][ev]; ax[2].text(b.get_x() + b.get_width() / 2, b.get_height() + .01, f"{x['n_orig_higher']}/{x['n']}", ha="center", fontsize=7)
        ax[2].axhline(.5, c="gray", ls=":"); ax[2].set_xticks(np.arange(len(ts)) + w2 / 2); ax[2].set_xticklabels(ts); ax[2].set_ylim(0, 1)
        ax[2].set_ylabel("rate original > violated"); ax[2].legend(fontsize=7); ax[2].set_title("Part 2: synthetic violations (aux)")
    else:
        ax[2].axis("off")
    fig.tight_layout()
    tmp = path + ".tmp.png"; fig.savefig(tmp, dpi=110); plt.close(fig); os.replace(tmp, path)


def cmd_select(a):
    sel = select_prompts(open(a.src).read().splitlines(), a.n)
    _atomic_csv(a.out, ["id", "prompt", "src_index"], sel)
    print(f"[b11] prompt {len(sel)} 개 → {a.out}", flush=True)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("select"); s.add_argument("--src", required=True); s.add_argument("--n", type=int, required=True); s.add_argument("--out", required=True)
    s = sub.add_parser("part1")
    s.add_argument("--list", required=True); s.add_argument("--vjs", required=True); s.add_argument("--videophy", required=True)
    s.add_argument("--videophy2", default=""); s.add_argument("--metrics", default=""); s.add_argument("--out_dir", required=True)
    s.add_argument("--vjs_sign", type=int, default=1, choices=[1, -1]); s.add_argument("--n_perm", type=int, default=10000); s.add_argument("--seed", type=int, default=0)
    s = sub.add_parser("part2")
    s.add_argument("--orig_vjs", required=True); s.add_argument("--orig_videophy", required=True); s.add_argument("--types", required=True)
    s.add_argument("--record_dir", required=True); s.add_argument("--eval_dir", required=True); s.add_argument("--out_dir", required=True)
    s = sub.add_parser("report"); s.add_argument("--eval_dir", required=True); s.add_argument("--min_pairs", type=int, default=30)
    a = ap.parse_args(argv)
    return {"select": cmd_select, "part1": cmd_part1, "part2": cmd_part2, "report": cmd_report}[a.cmd](a)


if __name__ == "__main__":
    main()
