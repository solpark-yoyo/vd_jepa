"""VideoREPA 평가 방식 표 (논문 표 그대로 4 열): baseline 과 ours arm 의 VideoPhy SA·PC, VideoPhy-2 SA·PC.

  python -m utils_local.physbench.vrepa_table --arm "baseline=<eval_dir>" --arm "ours (vjs_rw)=<eval_dir>" ... \
      --ref VideoREPA --out <dir>/vrepa_table   (→ .csv, .md)

입력: 각 <eval_dir> 의 videophy_per_video.csv (video, caption, sa, pc; utils_local.physbench.videophy_eval 출력),
      있으면 videophy2_per_video.csv (video, ..., sa, pc 1–5).
열 = VideoREPA 논문 표 그대로 4 개 (사용자 지시 2026-11-17: 다른 metric 추가 금지):
  VideoPhy SA·PC = 점수 ≥ 0.5 비율 % (evaluation/videophy/calculate_mean.py), VideoPhy-2 SA·PC = 점수 ≥ 4 비율 % (VIDEOPHY2/calculate_mean.py ratio_4).
표시 이름은 --arm 의 '=' 앞 (예 "ours (vjs_rw)"), 폴더 이름은 그대로.
"""
import argparse
import csv
import math
import os


def read(path):
    if not os.path.exists(path):
        return None
    with open(path, newline="") as f:
        return {r["video"]: (float(r["sa"]), float(r["pc"])) for r in csv.DictReader(f)}


def sign_p(up, down):
    n = up + down
    if n == 0:
        return float("nan")
    k = min(up, down)
    p = 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, p)


def pct(xs):
    return 100.0 * sum(xs) / len(xs) if xs else float("nan")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True, help='"표시 이름=eval_dir"')
    ap.add_argument("--ref", default="VideoREPA")
    ap.add_argument("--out", required=True, help="확장자 없는 출력 경로")
    a = ap.parse_args()
    arms = []
    for s in a.arm:
        name, d = s.rsplit("=", 1)
        arms.append((name.strip(), d.strip()))
    data = {n: (read(os.path.join(d, "videophy_per_video.csv")), read(os.path.join(d, "videophy2_per_video.csv"))) for n, d in arms}
    for n, (v1, _) in data.items():
        if v1 is None:
            raise SystemExit(f"[vrepa_table] {n}: videophy_per_video.csv 없음")
    # VideoREPA 표 그대로: VideoPhy SA·PC (점수 ≥ 0.5 비율 %, evaluation/videophy/calculate_mean.py),
    # VideoPhy-2 SA·PC (점수 ≥ 4 비율 %, evaluation/VIDEOPHY2/calculate_mean.py 의 ratio_4; VideoREPA Table 2). 다른 열은 넣지 않음.
    cols = ["arm", "n", "VideoPhy SA ↑", "VideoPhy PC ↑", "VideoPhy-2 SA ↑", "VideoPhy-2 PC ↑"]
    rows = []
    for n, _ in arms:
        v1, v2 = data[n]
        r = {"arm": n, "n": len(v1), "VideoPhy SA ↑": pct([s >= 0.5 for s, _ in v1.values()]),
             "VideoPhy PC ↑": pct([p >= 0.5 for _, p in v1.values()])}
        if v2:
            r["VideoPhy-2 SA ↑"] = pct([s >= 4 for s, _ in v2.values()])
            r["VideoPhy-2 PC ↑"] = pct([p >= 4 for _, p in v2.values()])
        rows.append(r)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)

    def fmt(v, c=""):
        if v is None or (isinstance(v, float) and math.isnan(v)):
            return ""
        if isinstance(v, float):
            return f"{v:.1f}"
        return str(v)
    tmp = a.out + ".csv.tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols); w.writeheader()
        for r in rows:
            w.writerow({c: fmt(r.get(c), c) for c in cols})
    os.replace(tmp, a.out + ".csv")
    tmp = a.out + ".md.tmp"
    with open(tmp, "w") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:
            f.write("| " + " | ".join(fmt(r.get(c), c) for c in cols) + " |\n")
    os.replace(tmp, a.out + ".md")
    print(open(a.out + ".md").read())


if __name__ == "__main__":
    main()
