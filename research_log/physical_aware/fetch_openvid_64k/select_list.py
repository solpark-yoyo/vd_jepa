"""Fixed list of OpenVid-1M clips to fetch: caption present, frame >= MIN_FRAMES, member of the zip index.

Same rule as utils_local/check/count_openvid.select (sorted names, random.Random(seed).shuffle, first n).
Usage: python select_list.py <OpenVid-1M.csv> <zip_index.csv> <out.csv> [n=64000] [min_frames=121] [seed=0]
The list is written tmp -> rename and never rewritten, so a restart keeps the same clips.
"""
import csv
import json
import os
import random
import sys

csv.field_size_limit(sys.maxsize)


def main():
    meta, index, out = sys.argv[1:4]
    n = int(sys.argv[4]) if len(sys.argv) > 4 else 64000
    min_frames = int(sys.argv[5]) if len(sys.argv) > 5 else 121
    seed = int(sys.argv[6]) if len(sys.argv) > 6 else 0
    if os.path.exists(out):
        print(f"[select] keep existing list {out}")
        return 0
    sizes = {}
    with open(index, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            sizes.setdefault(r["basename"], int(r["usize"]))
    names = set()
    n_meta = 0
    with open(meta, newline="", encoding="utf-8", errors="replace") as f:
        for r in csv.DictReader(f):
            n_meta += 1
            v = r.get("video")
            if v in sizes and r.get("caption") and float(r.get("frame") or 0) >= min_frames:
                names.add(v)
    pick = sorted(names)
    random.Random(seed).shuffle(pick)
    pick = pick[:n]
    if len(pick) < n:
        print(f"[select] Error: only {len(pick)} eligible clips, {n} wanted", file=sys.stderr)
        return 1
    os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
    with open(out + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["rank", "video"])
        w.writerows(enumerate(pick))
    os.replace(out + ".tmp", out)
    total = sum(sizes[v] for v in pick)
    info = {"n": len(pick), "min_frames": min_frames, "seed": seed, "n_meta_rows": n_meta, "n_eligible": len(names),
            "total_bytes": total}
    with open(out + ".json", "w", encoding="utf-8") as f:
        json.dump(info, f, indent=1)
    print(f"[select] {info}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
