"""B16 판정: vrepa_table csv 에서 우리 arm − 기준 arm (videorepa 재학습, videorepa_released) 의 4 열 차이 → json.
  python -m utils_local.physbench.b16_verdict <table.csv> <ref1,ref2> <out.json>"""
import csv, json, os, sys
rows = {r["arm"]: r for r in csv.DictReader(open(sys.argv[1]))}
refs = [x for x in sys.argv[2].split(",") if x in rows]
cols = ["VideoPhy SA ↑", "VideoPhy PC ↑", "VideoPhy-2 SA ↑", "VideoPhy-2 PC ↑"]
import math


def f(v):
    """표 값 → float (0–100 의 유한한 % 만; 빈 값·n/a·nan·inf·범위 밖은 None = 판단 불가)."""
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and 0 <= x <= 100 else None



ours = [a for a in rows if a not in ("baseline", "videorepa", "videorepa_released", "base")]
dd = lambda a, r, c: None if f(rows[a][c]) is None or f(rows[r][c]) is None else round(f(rows[a][c]) - f(rows[r][c]), 3)
d = {r: {a: {c: dd(a, r, c) for c in cols} for a in ours} for r in refs}
win = {r: [a for a in ours if all(d[r][a][c] is not None and d[r][a][c] > 0 for c in cols[:2])] for r in refs}
need = ["videorepa"] + ours
ok = "videorepa" in refs and ours and all(f(rows[a][c]) is not None for a in need for c in cols[:2])
v = "판단 불가" if not ok else ("예" if win["videorepa"] else "아니오")
out = {"verdict": v, "rule": "우리 arm 중 하나가 videorepa (재학습) 보다 VideoPhy SA·PC 둘 다 높음 (≥0.5 비율 %)", "ours": ours, "refs": refs,
       "diff_vs_ref": d, "winning": win}
json.dump(out, open(sys.argv[3] + ".tmp", "w"), ensure_ascii=False, indent=1); os.replace(sys.argv[3] + ".tmp", sys.argv[3])
print(v, json.dumps(win, ensure_ascii=False))
