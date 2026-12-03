"""GPU 여러 장으로 나눠 잰 정확 VJS 를 하나로 합침 (CPU).

  python -m utils_local.jepa_score.merge_scores --dir <measure --out 폴더> --list <list.csv>
폴더의 scores*.jsonl (shard 수가 달라도, 옛 합본이 있어도) 을 id 로 합쳐 scores.jsonl 을 tmp → rename 으로 씀. 목록의 video 수보다 유한한 점수가 적으면 멈춤."""
import argparse
import csv
import glob
import json
import math
import os
import sys


def merge(d):
    out = {}
    for p in sorted(glob.glob(os.path.join(d, "scores*.jsonl"))):
        with open(p, encoding="utf-8") as f:
            for line in f:
                try:
                    r = json.loads(line)
                except ValueError:
                    continue                            # 쓰다 끊긴 마지막 줄
                s = r.get("score")
                if isinstance(s, (int, float)) and not isinstance(s, bool) and math.isfinite(s):
                    out[r["id"]] = line.rstrip("\n")
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(); ap.add_argument("--dir", required=True); ap.add_argument("--list", required=True)
    a = ap.parse_args(argv)
    with open(a.list, newline="", encoding="utf-8") as f:
        want = {r["video"] for r in csv.DictReader(f)}
    got = merge(a.dir)
    miss = sorted(want - set(got))
    if miss:
        raise SystemExit(f"[merge_scores] {a.dir}: 목록 {len(want)} 개 중 {len(miss)} 개의 점수가 없음 (측정을 마저), 예 {miss[:3]}")
    rows = {k: got[k] for k in want}                    # 목록에 있는 video 만
    p = os.path.join(a.dir, "scores.jsonl")
    tmp = f"{p}.{os.getpid()}.tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        f.write("\n".join(rows[k] for k in sorted(rows)) + "\n")
    os.replace(tmp, p)
    print(f"[merge_scores] {len(rows)} 개 → {p}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
