"""Major / minor videos by JEPA-SCORE (major = highest score, minor = lowest).

  python -m utils_local.jepa_score.topk_video --scores_dir <measure out> --data_root <clips> \
      --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out <measure out>/topk

  scores_sorted.csv              every video, highest score first (rank, id, score, n_clipped, sv_max, sv_min, total_s, peak_vram_mib)
  top{n}_{major,minor}.csv       rank, id, score
  top{n}_{major,minor}_sheet.png one row per video: the frames the model saw (evenly spaced `sheet_frames` of T)
  top{n}_{major,minor}.gif       grid of the n videos playing the T model frames
n larger than half of the measured videos is skipped (major and minor would overlap).
"""
import argparse
import csv
import glob
import math
import os
import sys

import numpy as np
from PIL import Image, ImageDraw

from . import videos
from . import vjepa2_score as V
from .measure import read_jsonl

LABEL_H = 14


def read_scores(scores_dir):
    rows = {}
    for p in sorted(glob.glob(os.path.join(scores_dir, "scores*.jsonl"))):
        for r in read_jsonl(p):
            rows[r["id"]] = r
    return list(rows.values())


def read_timing(scores_dir):
    out = {}
    for p in sorted(glob.glob(os.path.join(scores_dir, "timing*.csv"))):
        with open(p, newline="") as f:
            for row in csv.DictReader(f):
                try:
                    float(row["total_s"])
                except (TypeError, ValueError, KeyError):
                    continue
                out[row["id"]] = row
    return out


def model_frames(processor, data_root, rec):
    """The frames the model saw for this record -> uint8 [T, H, W, 3]."""
    frames = videos.read_frames(os.path.join(data_root, rec["id"]), rec["frames"])  # already in the transformed order
    if rec.get("transform") == "hflip":
        frames = frames.flip(-1)
    return V.unnormalize(processor, V.preprocess(processor, frames)).permute(0, 2, 3, 1).numpy()


def thumb(arr, size):
    return np.asarray(Image.fromarray(arr).resize((size, size), Image.BILINEAR))


def sheet(clips, labels, ncol, size, pad=2):
    """clips: list of [T, H, W, 3] -> PNG, one row per clip with a text label above it."""
    row_h = LABEL_H + size + pad
    canvas = Image.new("RGB", (ncol * (size + pad) + pad, len(clips) * row_h + pad), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, (clip, label) in enumerate(zip(clips, labels)):
        y = pad + r * row_h
        draw.text((pad, y), label, fill=(0, 0, 0))
        for c, t in enumerate(np.linspace(0, len(clip) - 1, ncol).round().astype(int)):
            canvas.paste(Image.fromarray(thumb(clip[t], size)), (pad + c * (size + pad), y + LABEL_H))
    return canvas


def grid_gif(clips, path, size, fps, pad=2):
    side = int(math.ceil(math.sqrt(len(clips))))
    rows = int(math.ceil(len(clips) / side))
    frames = []
    for t in range(len(clips[0])):
        canvas = Image.new("RGB", (side * (size + pad) + pad, rows * (size + pad) + pad), (255, 255, 255))
        for n, clip in enumerate(clips):
            r, c = divmod(n, side)
            canvas.paste(Image.fromarray(thumb(clip[t], size)), (pad + c * (size + pad), pad + r * (size + pad)))
        frames.append(canvas)
    frames[0].save(path, save_all=True, append_images=frames[1:], duration=int(round(1000 / max(fps, 1e-6))), loop=0)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores_dir", required=True, help="output dir of measure (scores*.jsonl, timing*.csv)")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--model_key", required=True, help="checkpoint dir (only its video preprocessor config is read)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--ns", default="9,25", help="top sizes")
    ap.add_argument("--thumb", type=int, default=96, help="thumbnail side in px")
    ap.add_argument("--sheet_frames", type=int, default=8)
    ap.add_argument("--gif", type=int, default=1)
    ap.add_argument("--gif_fps", type=float, default=4.0)
    a = ap.parse_args(argv)

    os.makedirs(a.out, exist_ok=True)
    rows = [r for r in read_scores(a.scores_dir) if r.get("score") is not None]
    timing = read_timing(a.scores_dir)
    major = sorted(rows, key=lambda r: -r["score"])
    print(f"[topk] {len(rows)} scored videos")
    write_csv(os.path.join(a.out, "scores_sorted.csv"),
              ["rank", "id", "score", "n_clipped", "sv_max", "sv_min", "total_s", "peak_vram_mib"],
              [(i + 1, r["id"], r["score"], r.get("n_clipped"), r.get("sv_max"), r.get("sv_min"),
                timing.get(r["id"], {}).get("total_s", ""), timing.get(r["id"], {}).get("peak_vram_mib", ""))
               for i, r in enumerate(major)])
    processor = V.load_processor(a.model_key)
    cache = {}

    def clip_of(r):
        if r["id"] not in cache:
            cache[r["id"]] = model_frames(processor, a.data_root, r)
        return cache[r["id"]]

    for n in [int(v) for v in a.ns.split(",") if v]:
        if 2 * n > len(rows):
            print(f"[topk] top {n}: skipped (only {len(rows)} videos)")
            continue
        for end, order in (("major", major), ("minor", major[::-1])):
            top = order[:n]
            write_csv(os.path.join(a.out, f"top{n}_{end}.csv"), ["rank", "id", "score"],
                      [(i + 1, r["id"], r["score"]) for i, r in enumerate(top)])
            clips = [clip_of(r) for r in top]
            labels = [f"{end} #{i + 1}  score {r['score']:.2f}  {r['id']}" for i, r in enumerate(top)]
            sheet(clips, labels, a.sheet_frames, a.thumb).save(os.path.join(a.out, f"top{n}_{end}_sheet.png"))
            if a.gif:
                grid_gif(clips, os.path.join(a.out, f"top{n}_{end}.gif"), a.thumb, a.gif_fps)
    print(f"[topk] written to {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
