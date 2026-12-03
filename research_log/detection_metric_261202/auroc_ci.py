"""n100 점수 csv → metric 별 영상 AUROC (전체 threshold 하나; 위반 vs 정상 영상) 와 bootstrap 95% CI (1000 회, seed 0; LikePhys 장면 단위, IntPhys 2 짝 단위). 읽기만 + 표 파일 하나.
Majority·OR 같은 합의 행은 영상 점수가 없어 AUROC 를 정의하지 않음."""
import os, sys
import numpy as np
R = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
sys.path.insert(0, R)
from utils_local.physical_aware.detection_metric import violation_pair_accuracy as V
REC = os.path.abspath(sys.argv[1]) if len(sys.argv) > 1 else os.path.join(R, "workdir/_analysis/physical_aware/violation_pair_accuracy/n100/record")
MET = [(f"GEOPHYS {V.GEO_NAME[b]}{t}", f"geo_{b}", (b, var)) for t, _, var in V.GEO_VARIANTS for b in ("dinov2", "dinov3", "cornet", "vonenet")] + [("VideoMAE recon error", "videomae", "score"), ("WMReward (ViT-g, 공식)", "wm_vitg", "score"),
      ("WMReward (ViT-L)", "wm_vitl", "score"), ("VoE s4", "voe", "s4"), ("VoE s8", "voe", "s8"), ("VoE s12", "voe", "s12"), ("ours (VoE)", "voe", "voe_mean")]
rows = []
for name, m, col in MET:
    r = [name]
    for ds in ("likephys", "intphys2"):
        ps = V.load_pairs(ds, REC); s = V.read_scores(REC, ds, m); c = V.geo_col(ds, *col) if m.startswith("geo_") else col; s = s[c]
        units = {}
        for p in ps:
            k = p["group"] if ds == "likephys" else p["pair"]
            u = units.setdefault(k, (dict(), dict())); u[0][p["invalid"]] = s[p["invalid"]]; u[1][p["valid"]] = s[p["valid"]]
        U = [(list(a.values()), list(b.values())) for a, b in units.values()]
        au = lambda us: 100 * V.auroc(np.concatenate([x[0] for x in us]), np.concatenate([x[1] for x in us]))
        rng = np.random.default_rng(0); bs = [au([U[i] for i in rng.integers(0, len(U), len(U))]) for _ in range(1000)]
        lo, hi = np.percentile(bs, [2.5, 97.5]); r += [f"{au(U):.1f} [{lo:.1f}, {hi:.1f}]"]
    rows.append(r)
txt = "\n## AUROC (%, 전체 threshold 하나; 위반 vs 정상 영상), bootstrap 95% CI (1000 회; LikePhys 장면 단위, IntPhys 2 짝 단위)\n\n| Method | LikePhys AUROC ↑ | IntPhys 2 AUROC ↑ |\n|---|---|---|\n" + "\n".join("| " + " | ".join(r) + " |" for r in rows) + "\n\n- 합의 행 (Majority·OR·공식 투표) 은 영상 하나의 점수가 없어 정의하지 않음. 짝 수는 표 본문 참고.\n"
print(txt)
for p in (os.path.join(os.path.dirname(REC), "results", "violation_pair_accuracy.md"), os.path.join(os.path.dirname(os.path.abspath(__file__)), f"violation_pair_accuracy_{os.path.basename(os.path.dirname(REC))}.md")):
    if not os.path.exists(p):
        continue
    t = open(p).read()
    if "## AUROC (%, 전체 threshold" not in t:
        open(p, "a").write(txt)
