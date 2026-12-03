"""Top-1 VJS 대 base·WMReward 짝 차 (VideoPhy-2 PC; prompt 단위 bootstrap 10k 95% CI, 부호 검정 p) + 5 행 표 + 겹친 56 영상 결정성 대조. CPU."""
import csv, json, sys
import numpy as np
from scipy.stats import binomtest
M = "workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers"
ARMS = [("base", "bon_base"), ("WMReward", "bon_wmreward"), ("ours (Full VJS)", "bon_vjs"), ("ours (VoE)", "bon_voe"), ("ours (Top-1 VJS)", "bon_aprx_vjs_top1"), ("ours (Top-2 VJS)", "bon_aprx_vjs_top2"), ("ours (Top-4 VJS)", "bon_aprx_vjs_top4")]
import os
ARMS = [a for a in ARMS if os.path.exists(f"workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/{a[1]}/ncand=4/eval/physical_aware/videophy2/first100/videophy2_per_video.csv")]
def rd(p, key="video"): return {r[key]: r for r in csv.DictReader(open(p))}
def load(d):
    s = rd(f"{M}/{d}/ncand=4/record/videophy/first100/selection.csv", "prompt_id")
    v1 = rd(f"{M}/{d}/ncand=4/eval/physical_aware/videophy/first100/videophy_per_video.csv")
    v2 = rd(f"{M}/{d}/ncand=4/eval/physical_aware/videophy2/first100/videophy2_per_video.csv")
    return {p: dict(cand=r["chosen_video"], sa1=float(v1[r["video"]]["sa"]), pc1=float(v1[r["video"]]["pc"]),
                    sa2=float(v2[r["video"]]["sa"]), pc2=float(v2[r["video"]]["pc"])) for p, r in s.items()}
D = {n: load(d) for n, d in ARMS}
P = sorted(D["base"]); assert all(sorted(D[n]) == P for n in D) and len(P) == 100
out = ["| row | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ (≥4, mean) | VideoPhy-2 PC↑ (≥4, mean) |", "|---|---|---|---|---|"]
for n, _ in ARMS:
    a = lambda k, f: np.mean([f(D[n][p][k]) for p in P])
    out.append(f"| {n} | {a('sa1', lambda x: x >= .5):.2f} | {a('pc1', lambda x: x >= .5):.2f} | {a('sa2', lambda x: x >= 4):.2f} ({a('sa2', float):.2f}) | {a('pc2', lambda x: x >= 4):.2f} ({a('pc2', float):.2f}) |")
rng = np.random.default_rng(0); B = rng.integers(0, 100, (10000, 100))
out += ["", "Paired diff on VideoPhy-2 PC (prompt 단위 n=100, bootstrap 10k 95% CI, two-sided sign test on non-ties)", "| diff | metric | mean | 95% CI | win/tie/loss | sign p |", "|---|---|---|---|---|---|"]
for T in [n for n, _ in ARMS if "Top-" in n]:
  for ref in ["base", "WMReward"]:
    for name, f in [("PC≥4", lambda x: float(x >= 4)), ("PC mean", float)]:
        d = np.array([f(D[T][p]["pc2"]) - f(D[ref][p]["pc2"]) for p in P])
        bm = d[B].mean(1); w, l = int((d > 0).sum()), int((d < 0).sum())
        pv = binomtest(w, w + l).pvalue if w + l else 1.0
        out.append(f"| {T[6:-1]} − {ref} | {name} | {d.mean():+.3f} | [{np.percentile(bm, 2.5):+.3f}, {np.percentile(bm, 97.5):+.3f}] | {w}/{100-w-l}/{l} | {pv:.3f} |")
# 결정성: 같은 후보 영상을 다른 arm 이 평가한 점수와 비교 (Top-k arm 마다)
base_arms = [n for n, _ in ARMS if "Top-" not in n]
for T in [n for n, _ in ARMS if "Top-" in n]:
    mx = 0.0; n = 0
    for p in P:
        for o in base_arms:
            if D[o][p]["cand"] == D[T][p]["cand"]:
                n += 1; mx = max(mx, *(abs(D[o][p][k] - D[T][p][k]) for k in ("sa1", "pc1", "sa2", "pc2")))
    diffseed = sum(D[T][p]["cand"] != D["ours (Full VJS)"][p]["cand"] for p in P)
    out.append(f"{T}: picks ≠ Full VJS {diffseed}/100; determinism check {n} shared (prompt, arm) videos, max |score diff| = {mx:.4g}")
print("\n".join(out)); open(sys.argv[1], "w").write("\n".join(out) + "\n")
