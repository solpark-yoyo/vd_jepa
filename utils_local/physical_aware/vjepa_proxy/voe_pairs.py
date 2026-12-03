"""IntPhys 2 짝 구분 (CPU, 평가만) — ours (VoE) 가 같은 장면의 Possible·Impossible 짝에서 Possible 을 더 타당하게 매기는지 (2026-11-30 사용자).

IntPhys 2 (CC BY-NC 4.0) 는 평가에만 씀 (학습·조정 없음). 영상·짝 = leading_sgv_intphys2_pairs 의 장면 100 × 짝 (record/intphys2/{list.csv (scene·label), clips/}).
VoE 점수 = plugins.voe_surprise 와 같은 식: 원자료 (extract v2: 24 fps 로 다시 고른 4 초 clip) 에서 context c ∈ {4, 8, 12} frame 마다
  S_c = max_{window, 예측 tubelet} (token 평균 1 − cos), VoE = mean_c rank(−S_c) / n (n = 영상 200 개 안 평균 순위; 클수록 타당).
  짝 비교는 같은 순서인 정수 2·Σ_c rank(−S_c) 로 (실수 반올림 없이 동점 판정).
짝 판정: 장면마다 VoE(Possible) > VoE(Impossible) 이면 맞음, 같으면 0.5. 정확도 = 맞음 / 짝 수.
p: 정확한 이항 sign test (귀무 = 0.5; 동점 짝은 빼고), 한쪽 (정확도 > 0.5) 과 양쪽 둘 다. 같은 표에 기존 점수 (Full VJS·WMReward·VideoPhy PC,
db100 eval/intphys2/proxy_pc_videos.csv; 같은 clip) 와 VoE 의 context 별 S_c 도 같은 규칙으로.
출력: <out>/eval/intphys2_pairs.json, <out>/results/intphys2_pairs.{md,csv}, <out>/eval/intphys2_pair_scores.csv (영상별). 매번 다시 (tmp → rename).

  python -m utils_local.physical_aware.vjepa_proxy.voe_pairs --pairs <leading_sgv_intphys2_pairs>/record/intphys2 --raw <out>/record/intphys2/vjepa_raw_v2 \
         --db100 <topk_vjs_and_wmreward_track_pc_db100> --out <out>
"""
import argparse
import csv
import json
import math
import os
import sys

import numpy as np
from scipy import stats

from utils_local.physical_aware.vjepa_proxy.extract import check_in_workdir, file_sha, raw_ok, raw_path

CFGS = ("s4f_c4", "s4f_c8_24", "s4f_c12")


def sign_p(k, n):
    """정확한 이항 sign test: (한쪽 P(X ≥ k), 양쪽 min(1, 2·min(P(X ≥ k), P(X ≤ k)))), X ~ Bin(n, 0.5)."""
    if n == 0:
        return None, None
    up = float(stats.binom.sf(k - 1, n, 0.5)); lo = float(stats.binom.cdf(k, n, 0.5))
    return up, min(1.0, 2 * min(up, lo))


def pair_acc(scores, pairs):
    """scores {video: 값 (클수록 타당)}, pairs [(scene, possible, impossible)] → dict."""
    win = sum(scores[p] > scores[q] for _, p, q in pairs); tie = sum(scores[p] == scores[q] for _, p, q in pairs)
    n = len(pairs); acc = (win + 0.5 * tie) / n
    p1, p2 = sign_p(win, n - tie)
    return {"n_pairs": n, "acc": acc, "wins": win, "ties": tie, "sign_p_one_sided": p1, "sign_p_two_sided": p2}


def read_pairs(d):
    rows = list(csv.DictReader(open(os.path.join(d, "list.csv"), newline="", encoding="utf-8")))
    sc = {}
    for r in rows:
        lab = r["label"].split("_")[-1]
        if lab not in ("Possible", "Impossible"):
            raise SystemExit(f"[voe_pairs] 모르는 label {r['label']}")
        if lab in sc.setdefault(r["scene"], {}):
            raise SystemExit(f"[voe_pairs] 장면 {r['scene']} 에 {lab} 가 둘")
        sc[r["scene"]][lab] = r["video"]
    bad = [s for s, x in sc.items() if set(x) != {"Possible", "Impossible"}]
    if bad:
        raise SystemExit(f"[voe_pairs] 짝이 안 맞는 장면 {bad[:3]}")
    ids = [r["video"] for r in rows]   # 같은 영상을 두 짝에 쓰지 않게 (id·clip 파일 이름 모두; Codex voe_pairs r1)
    if len(set(ids)) != len(ids) or len({os.path.basename(v) for v in ids}) != len(ids) or len(ids) != 2 * len(sc):
        raise SystemExit("[voe_pairs] 영상 id·clip 이름이 겹치거나 짝 수 × 2 ≠ 영상 수")
    return [r["video"] for r in rows], [(s, x["Possible"], x["Impossible"]) for s, x in sorted(sc.items(), key=lambda t: int(t[0]))]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n_pairs", type=int, default=100, help="있어야 하는 장면 짝 수 (leading_sgv_intphys2_pairs 는 100)")
    ap.add_argument("--pairs", required=True); ap.add_argument("--raw", required=True); ap.add_argument("--db100", required=True); ap.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    for d in ("", "eval", "results"):   # 각 출력 폴더의 실제 위치가 workdir 안 (symlink 포함; Codex voe_pairs r1)
        check_in_workdir(os.path.join(a.out, d, "x"))
    outs = [os.path.join(a.out, "results", "intphys2_pairs.md"), os.path.join(a.out, "results", "intphys2_pairs.csv"),
            os.path.join(a.out, "eval", "intphys2_pairs.json"), os.path.join(a.out, "eval", "intphys2_pair_scores.csv")]
    for o in outs:   # 이번 입력이 검증을 못 넘으면 옛 결과가 남지 않게 먼저 지움
        if os.path.exists(o):
            os.remove(o)
    cj = json.load(open(os.path.join(a.raw, "condition.json"), encoding="utf-8"))
    if cj.get("raw_ver") != "v2" or cj.get("base_fps") != 24.0 or cj.get("pool_root"):
        raise SystemExit(f"[voe_pairs] 원자료 추출 조건이 VoE 정의 (v2, 24 fps, db 모드) 와 다름: {cj.get('raw_ver')} {cj.get('base_fps')} {cj.get('pool_root')}")
    from utils_local.physical_aware.vjepa_proxy.extract import CONFIGS_V2, ckpt_fp
    from utils_local.physical_aware.wmreward_bon import VITL_LOCAL
    from utils_local.physical_aware.vjepa_proxy.extract import CODE_VER, WIN, WSTRIDE
    want = [[c[0], c[1], c[2], list(c[3])] + list(c[4:]) for c in CONFIGS_V2]
    if cj["configs"] != want or cj.get("win") != WIN or cj.get("wstride") != WSTRIDE or cj.get("code_ver") != CODE_VER or cj.get("ckpt_fp") != ckpt_fp(VITL_LOCAL):
        raise SystemExit("[voe_pairs] 원자료의 설정 (configs·window·code 판)·V-JEPA 2 가중치 지문이 지금과 다름 (Codex voe_pairs r2)")
    vids, pairs = read_pairs(a.pairs)
    if len(pairs) != a.n_pairs:
        raise SystemExit(f"[voe_pairs] 짝 {len(pairs)} 개 ≠ --n_pairs {a.n_pairs}")
    S = {c: {} for c in CFGS}; miss = []
    for v in vids:
        p = raw_path(a.raw, v)
        if not raw_ok(p, file_sha(os.path.join(a.pairs, "clips", os.path.basename(v))), "v2"):
            miss.append(v); continue
        with np.load(p, allow_pickle=False) as z:
            for c in CFGS:
                e = z[f"err_{c}"].astype(np.float64)
                if e.size == 0:
                    raise SystemExit(f"[voe_pairs] {v} {c}: window 없음")
                S[c][v] = float(e.mean((2, 3)).max())
    if miss:
        raise SystemExit(f"[voe_pairs] 원자료가 없거나 clip 이 바뀐 영상 {len(miss)} 개 (예 {miss[:3]}) → extract 를 먼저")
    n = len(vids)
    # 순위 (반정수) 합 × 2 = 정수 → 승패·동점을 실수 반올림 없이 판정 (Codex voe_pairs r1); 표시용 VoE = 합 / (3n)
    rsum2 = np.sum([np.rint(2 * stats.rankdata([-S[c][v] for v in vids])).astype(np.int64) for c in CFGS], 0)
    voe = dict(zip(vids, rsum2.tolist()))
    base = {r["video"]: r for r in csv.DictReader(open(os.path.join(a.db100, "eval", "intphys2", "proxy_pc_videos.csv"), newline="", encoding="utf-8"))}
    rows = {"ours (VoE)": voe}
    for c, lab in zip(CFGS, ("VoE · context 4 만", "VoE · context 8 만", "VoE · context 12 만")):
        rows[lab] = {v: -S[c][v] for v in vids}
    for col, lab in (("full_vjs", "ours (Full VJS)"), ("wmreward", "WMReward"), ("pc", "(참고) VideoPhy PC")):
        if any(v not in base for v in vids):
            raise SystemExit(f"[voe_pairs] db100 IntPhys 2 점수에 빠진 영상")
        rows[lab] = {v: float(base[v][col]) for v in vids}
        if not all(math.isfinite(x) for x in rows[lab].values()):
            raise SystemExit(f"[voe_pairs] {col} 에 유한하지 않은 값")
    # WMReward 점수가 지금 clip 에서 잰 것인지 (scores.jsonl 의 video_fp; Codex voe_pairs r1). Full VJS·PC 는 같은 run 의 같은 목록·clip.
    from utils_local.jepa_reward.wan import file_fp
    wfp = {}
    for line in open(os.path.join(a.db100, "record", "intphys2", "wmreward", "scores.jsonl"), encoding="utf-8"):
        try:
            r = json.loads(line); wfp[r["cand_video"]] = r.get("video_fp")
        except (json.JSONDecodeError, KeyError):
            continue
    badfp = [v for v in vids if wfp.get(os.path.basename(v)) != file_fp(os.path.join(a.pairs, "clips", os.path.basename(v)))]
    if badfp:
        raise SystemExit(f"[voe_pairs] WMReward 점수의 clip 지문이 지금 clip 과 다른 영상 {len(badfp)} 개 (예 {badfp[:2]})")
    res = {lab: pair_acc(sc, pairs) for lab, sc in rows.items()}
    order = ["ours (Full VJS)", "WMReward", "ours (VoE)", "VoE · context 4 만", "VoE · context 8 만", "VoE · context 12 만", "(참고) VideoPhy PC"]
    f3 = lambda x: "—" if x is None else f"{x:.3f}"
    md = ["| Proxy | k (맞음) | 틀림 | 동점 | n (동점 제외) | 정확도 (동점 0.5) ↑ | 한쪽 p = P(X ≥ k) | 양쪽 p |", "|---|---:|---:|---:|---:|---:|---:|---:|"]
    md += [f"| {k} | {res[k]['wins']} | {res[k]['n_pairs'] - res[k]['wins'] - res[k]['ties']} | {res[k]['ties']} | {res[k]['n_pairs'] - res[k]['ties']} | {res[k]['acc']:.3f} | "
           f"{f3(res[k]['sign_p_one_sided'])} | {f3(res[k]['sign_p_two_sided'])} |" for k in order]
    md += ["", f"IntPhys 2 장면 {len(pairs)} × (Possible, Impossible) 짝, 짝 정확도 = Possible 을 더 타당하게 매긴 비율 (동점 0.5), 우연 0.5. "
           "p = 정확한 이항 sign test (동점 짝 제외; 한쪽 = 정확도 > 0.5 방향). 같은 4 초 clip, 학습 없음 (IntPhys 2 는 평가에만)."]
    for d in ("eval", "results"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    def atomic(p, s):
        t = p + f".tmp.{os.getpid()}"; open(t, "w", encoding="utf-8").write(s); os.replace(t, p)
    atomic(os.path.join(a.out, "results", "intphys2_pairs.md"), "\n".join(md) + "\n")
    import io
    def csvtxt(header, rowsx):
        b = io.StringIO(); w = csv.writer(b, lineterminator="\n"); w.writerow(header); w.writerows(rowsx); return b.getvalue()
    atomic(os.path.join(a.out, "results", "intphys2_pairs.csv"), csvtxt(["proxy", "acc", "wins", "ties", "n_pairs", "sign_p_one_sided", "sign_p_two_sided"],
           [[k, res[k]["acc"], res[k]["wins"], res[k]["ties"], res[k]["n_pairs"], res[k]["sign_p_one_sided"], res[k]["sign_p_two_sided"]] for k in order]))
    atomic(os.path.join(a.out, "eval", "intphys2_pairs.json"), json.dumps({"definition": __doc__, "metrics": res}, ensure_ascii=False, indent=1))
    atomic(os.path.join(a.out, "eval", "intphys2_pair_scores.csv"), csvtxt(["video", "scene", "label"] + order,
           [[v, s, lab] + [float(rows[k][v]) / (2 * len(CFGS) * n) if k == "ours (VoE)" else float(rows[k][v]) for k in order] for s, p, q in pairs for v, lab in ((p, "Possible"), (q, "Impossible"))]))
    print("\n".join(md), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
