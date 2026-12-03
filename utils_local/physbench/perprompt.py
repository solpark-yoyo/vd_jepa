"""B15: arm 마다 prompt 별 점수를 나란히 (VideoREPA 표의 4 열 = VideoPhy SA·PC, VideoPhy-2 SA·PC 의 원점수; 새 metric 없음).

  python -m utils_local.physbench.perprompt --arm "이름=<eval_dir>" ... --out <확장자 없는 경로> [--check "<eval_dir>=<옛 videophy_per_video.csv>"]
입력: 각 <eval_dir> 의 videophy_per_video.csv·videophy2_per_video.csv (video, caption, sa, pc; utils_local.physbench.videophy_eval 출력).
  행 = caption (arm 마다 video 이름이 달라도 caption 으로 맞춤). 모든 arm 의 caption 집합이 같아야 함 (아니면 멈춤).
출력: <out>.csv (caption, arm, VideoPhy SA, VideoPhy PC, VideoPhy-2 SA, VideoPhy-2 PC), <out>.md (같은 표).
--check: 같은 caption 의 VideoPhy SA·PC 가 옛 per-video csv (예 B8_ref) 와 같은지 (|차| 최대값을 <out>_check.json 에; 점수 재현 확인용).
"""
import argparse
import csv
import json
import math
import os


def read(path):
    """caption → (sa, pc). 점수가 유한하지 않거나 범위 (VideoPhy 0–1, VideoPhy-2 0–5) 밖이거나 caption 이 겹치면 멈춤."""
    if not os.path.exists(path):
        return None
    hi = 5.0 if os.path.basename(path).startswith("videophy2") else 1.0
    out = {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            v = (float(r["sa"]), float(r["pc"]))
            if not all(math.isfinite(x) and 0.0 <= x <= hi for x in v):
                raise SystemExit(f"[perprompt] {path}: 잘못된 점수 {v} ({r['caption']})")
            if r["caption"] in out:
                raise SystemExit(f"[perprompt] {path}: caption 이 겹침 ({r['caption']})")
            out[r["caption"]] = v
    return out


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", action="append", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--check", action="append", default=[])
    a = ap.parse_args(argv)
    arms = [tuple(x.strip() for x in s.rsplit("=", 1)) for s in a.arm]
    data = {}
    for n, d in arms:
        v1 = read(os.path.join(d, "videophy_per_video.csv"))
        if v1 is None:
            raise SystemExit(f"[perprompt] {n}: videophy_per_video.csv 없음 ({d})")
        data[n] = (v1, read(os.path.join(d, "videophy2_per_video.csv")))
    caps = set(data[arms[0][0]][0])
    for n, (v1, v2) in data.items():
        if set(v1) != caps or (v2 is not None and set(v2) != caps):
            raise SystemExit(f"[perprompt] {n}: caption 집합이 첫 arm 과 다름")
    cols = ["caption", "arm", "VideoPhy SA", "VideoPhy PC", "VideoPhy-2 SA", "VideoPhy-2 PC"]
    rows = []
    for c in sorted(caps):
        for n, _ in arms:
            v1, v2 = data[n]
            rows.append([c, n, repr(v1[c][0]), repr(v1[c][1]), repr(v2[c][0]) if v2 else "", repr(v2[c][1]) if v2 else ""])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    tmp = a.out + ".csv.tmp"
    with open(tmp, "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f); w.writerow(cols); w.writerows(rows)
    os.replace(tmp, a.out + ".csv")
    tmp = a.out + ".md.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("| " + " | ".join(cols) + " |\n|" + "---|" * len(cols) + "\n")
        for r in rows:   # md 만 반올림 (csv 는 원래 정밀도)
            f.write("| " + " | ".join(r[:2] + [f"{float(x):.3f}" if x else "" for x in r[2:]]) + " |\n")
    os.replace(tmp, a.out + ".md")
    if a.check:
        res = {}
        for s in a.check:
            d, ref = s.rsplit("=", 1)
            cur, old = read(os.path.join(d, "videophy_per_video.csv")), read(ref)
            if cur is None or old is None:
                raise SystemExit(f"[perprompt] --check 입력 없음: {s}")
            miss = [c for c in cur if c not in old]
            if miss:
                raise SystemExit(f"[perprompt] --check: {ref} 에 없는 caption {len(miss)} 개 (예 {miss[:2]})")
            dm = max(max(abs(cur[c][0] - old[c][0]), abs(cur[c][1] - old[c][1])) for c in cur)
            res[d] = {"ref": ref, "n": len(cur), "max_abs_diff": dm}
        tmp = a.out + "_check.json.tmp"
        json.dump(res, open(tmp, "w"), ensure_ascii=False, indent=1)
        os.replace(tmp, a.out + "_check.json")
        print(f"[perprompt] check: {res}")
    print(f"[perprompt] {len(caps)} caption × {len(arms)} arm → {a.out}.csv")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
