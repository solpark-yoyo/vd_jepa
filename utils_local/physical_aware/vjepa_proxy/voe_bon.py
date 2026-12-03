"""VoE surprise 점수를 Best-of-N 후보 묶음에 (CPU) — main table (B24) 의 voe arm 용 (2026-11-29 사용자: VoE 로 BoN sampling inference).

VoE surprise (plugins.voe_surprise 와 같은 식; Garrido et al. 2025 의 VoE 집계를 V-JEPA 2 surprise 에):
  후보 영상 (4 초, 24 fps 로 다시 고름) 의 extract v2 원자료에서 context c ∈ {4, 8, 12} frame 마다
  S_c = max_{window, 예측 tubelet} (token 평균 1 − cos(예측 latent, target latent))   (24 fps 열의 간격 4, window 4 칸 씩)
  VoE = mean_c rank(−S_c) / n   (rank = 후보 묶음 전체 n 개 안의 평균 순위; 클수록 덜 놀람 = 타당)
  b24_bon select --rule voe 는 slot 마다 VoE 가 가장 큰 후보 (같으면 앞 후보).
입력: <pool>/candidates.csv, 원자료 <pool>/voe/vjepa_raw_v2 (extract --raw_ver v2 --data_root <pool>/cand --list <pool>/cand_list.csv; 가운데 4 초).
출력: <pool>/voe/scores.csv (cand_video, voe, s4, s8, s12, video_fp = wmreward_bon 과 같은 file_fp). 매번 다시 (tmp → rename).

  python -m utils_local.physical_aware.vjepa_proxy.voe_bon score --cands <pool>/candidates.csv --cand_root <pool>/cand --raw <pool>/voe/vjepa_raw_v2 --out <pool>/voe/scores.csv
"""
import argparse
import csv
import os
import sys

import numpy as np
from scipy import stats

from utils_local.physical_aware.vjepa_proxy.extract import file_sha, raw_ok, raw_path

CFGS = ("s4f_c4", "s4f_c8_24", "s4f_c12")


def max_surprise(raw, cfg):
    e = raw[f"err_{cfg}"].astype(np.float64)                 # [W, P, 16, 16]
    if e.size == 0:
        raise SystemExit(f"[voe_bon] {cfg}: window 없음")
    return float(e.mean((2, 3)).max())


def check_raw_condition(raw, cand_root):
    """원자료 condition.json 이 VoE 정의와 같은 추출 조건인지 (v2, 가운데 4 초, 섭동 없음, 이 후보 폴더; Codex voe_bon r1)."""
    import json
    from utils_local.physical_aware.vjepa_proxy.extract import ROOT
    p = os.path.join(raw, "condition.json")
    if not os.path.exists(p):
        raise SystemExit(f"[voe_bon] {p} 없음 (extract 를 먼저)")
    c = json.load(open(p, encoding="utf-8"))
    want = {"raw_ver": "v2", "center_sec": 4.0, "perts": "", "pool_root": os.path.relpath(os.path.realpath(cand_root), ROOT)}
    bad = {k: (c.get(k), v) for k, v in want.items() if c.get(k) != v}
    if bad:
        raise SystemExit(f"[voe_bon] 원자료 추출 조건이 다름 (지금, 기대): {bad}")


def cmd_score(a):
    from utils_local.jepa_reward.wan import file_fp
    from utils_local.physical_aware.vjepa_proxy.extract import check_in_workdir
    check_in_workdir(a.out); check_raw_condition(a.raw, a.cand_root)
    rows = list(csv.DictReader(open(a.cands, newline="")))
    vids = [r["cand_video"] for r in rows]
    if len(set(vids)) != len(vids):
        raise SystemExit("[voe_bon] 후보 영상 이름 중복")
    S = {c: [] for c in CFGS}; miss = []
    for v in vids:
        p = raw_path(a.raw, v); src = os.path.join(a.cand_root, v)
        if not os.path.exists(src) or not raw_ok(p, file_sha(src), "v2"):
            miss.append(v); continue
        with np.load(p, allow_pickle=False) as z:
            for c in CFGS:
                S[c].append(max_surprise(z, c))
    if miss:
        raise SystemExit(f"[voe_bon] 원자료가 없거나 영상이 바뀐 후보 {len(miss)} 개 (예 {miss[:3]}) → extract 를 같은 명령으로 이어서")
    n = len(vids)
    voe = np.mean([stats.rankdata(-np.array(S[c])) / n for c in CFGS], 0)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True); tmp = a.out + f".tmp.{os.getpid()}"
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f); w.writerow(["cand_video", "voe", "s4", "s8", "s12", "video_fp"])
        for i, v in enumerate(vids):
            w.writerow([v, repr(float(voe[i]))] + [repr(S[c][i]) for c in CFGS] + [file_fp(os.path.join(a.cand_root, v))])
    os.replace(tmp, a.out)
    import json   # 순위 점수는 후보 묶음 전체에 달림 → 그 묶음 (candidates.csv) 지문을 같이 (select 가 대조; Codex voe_bon r2)
    jt = a.out[:-4] + f".json.tmp.{os.getpid()}"
    json.dump({"cands_sha": file_sha(a.cands), "n": n, "cfgs": list(CFGS)}, open(jt, "w")); os.replace(jt, a.out[:-4] + ".json")
    print(f"[voe_bon] 후보 {n} 개 VoE → {a.out}", flush=True)
    return 0


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score"); s.add_argument("--cands", required=True); s.add_argument("--cand_root", required=True)
    s.add_argument("--raw", required=True); s.add_argument("--out", required=True)
    a = ap.parse_args(argv)
    return {"score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
