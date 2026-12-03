"""Random sample of OpenVid-1M: a fixed random order of the clip list, of which the first n are taken.

  python -m utils_local.jepa_score.openvid_sample --csv <OpenVid-1M.csv> --out <sample.csv> --n 1000 --seed 0

Order = sha256("<seed>:<video name>") ascending: it depends only on the seed and the file name, so
  - the same seed gives the same sample on every machine (no numpy / library dependence),
  - a larger n extends the sample (the smaller sample is its first rows; a measurement can be resumed and grown).
Eligible clips (default): more than T * (ceil(native fps) // fps) frames, i.e. one V-JEPA 2 clip window fits without
repeating frames (T=16, fps=4: about 4 s). --eligible 0 keeps every clip.
Output columns: rank (0 = first), video, then the other columns of the source csv.
"""
import argparse
import csv
import hashlib
import heapq
import math
import os
import sys


def sample_key(seed, video):
    return hashlib.sha256(f"{seed}:{video}".encode()).hexdigest()


def find_col(header, wanted, names):
    if wanted:
        if wanted not in header:
            raise SystemExit(f"Error: column '{wanted}' not in {header}")
        return wanted
    low = {h.strip().lower(): h for h in header}
    for n in names:
        if n in low:
            return low[n]
    return None


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True, help="OpenVid-1M.csv (one row per clip)")
    ap.add_argument("--out", required=True, help="sample csv to write")
    ap.add_argument("--n", type=int, required=True, help="sample size")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--eligible", type=int, default=1, help="1 = only clips with more than T * (ceil(native fps) // fps) frames")
    ap.add_argument("--video_col", default="")
    ap.add_argument("--frames_col", default="")
    ap.add_argument("--fps_col", default="")
    a = ap.parse_args(argv)

    csv.field_size_limit(1 << 30)
    total = eligible = dup = bad = 0
    seen = set()

    def rows():
        nonlocal total, eligible, dup, bad
        with open(a.csv, newline="", encoding="utf-8") as f:
            rd = csv.DictReader(f)
            header = rd.fieldnames or []
            vcol = find_col(header, a.video_col, ["video", "video_name", "filename", "file", "path"])
            if vcol is None:
                raise SystemExit(f"Error: no video column in {header} (use --video_col)")
            ncol = find_col(header, a.frames_col, ["frame", "frames", "num_frames", "n_frames"])
            fcol = find_col(header, a.fps_col, ["fps"])
            if a.eligible and (ncol is None or fcol is None):
                raise SystemExit(f"Error: frame count / fps columns not found in {header} "
                                 f"(use --frames_col --fps_col, or --eligible 0)")
            rows.header, rows.vcol = header, vcol
            for row in rd:
                total += 1
                v = (row.get(vcol) or "").strip()
                if not v or v in seen:
                    dup += 1
                    continue
                seen.add(v)
                if a.eligible:
                    try:
                        n, fps = float(row[ncol]), float(row[fcol])
                        if not n > a.T * max(1, int(math.ceil(fps) // a.fps)):
                            continue
                    except (TypeError, ValueError):
                        bad += 1
                        continue
                eligible += 1
                yield sample_key(a.seed, v), v, row

    picked = heapq.nsmallest(a.n, rows(), key=lambda t: t[0])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    other = [h for h in rows.header if h != rows.vcol]
    with open(a.out + ".tmp", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["rank", "video"] + other)
        for i, (_, v, row) in enumerate(picked):
            w.writerow([i, v] + [row.get(h, "") for h in other])
    os.replace(a.out + ".tmp", a.out)
    print(f"[sample] rows {total}, duplicate or empty names {dup}, unreadable frame/fps {bad}, eligible {eligible}, "
          f"written {len(picked)} (seed {a.seed}) -> {a.out}")
    if len(picked) < a.n:
        print(f"[sample] warning: only {len(picked)} eligible clips (< n={a.n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
