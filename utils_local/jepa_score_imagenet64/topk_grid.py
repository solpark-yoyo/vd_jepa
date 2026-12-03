"""Top-k views of JEPA-SCORE on ImageNet64.

  python -m utils_local.jepa_score_imagenet64.topk_grid --scores <out>/scores.jsonl --data_root datasets/imagenet64 --split val --out <out>/topk

major = highest score, minor = lowest score.
  per class : <out>/class_top{1,2,5}_{major,minor}_p{page}.png  (rows = classes, 100 classes per page)
              <out>/class_top{k}_{major,minor}.csv              (class, rank, id, score)
  all images: <out>/all_top{9,25,100}_{major,minor}.png         (3x3, 5x5, 10x10)
              <out>/all_top{n}_{major,minor}.csv
"""
import argparse
import csv
import json
import os

import numpy as np
from PIL import Image

from .imagenet64 import ImageNet64


def read_scores(path):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                try:
                    rows.append(json.loads(line))
                except json.JSONDecodeError:
                    pass
    return rows


def grid(images, ncol, pad=2):
    """images: list of uint8 [3, s, s] -> PIL image, row-major, ncol per row."""
    s = images[0].shape[-1]
    nrow = (len(images) + ncol - 1) // ncol
    canvas = np.full((nrow * (s + pad) + pad, ncol * (s + pad) + pad, 3), 255, dtype=np.uint8)
    for n, im in enumerate(images):
        r, c = divmod(n, ncol)
        y, x = pad + r * (s + pad), pad + c * (s + pad)
        canvas[y:y + s, x:x + s] = im.transpose(1, 2, 0)
    return Image.fromarray(canvas)


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scores", required=True, help="scores.jsonl from measure")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--split", default="val", choices=["train", "val"])
    ap.add_argument("--out", required=True)
    ap.add_argument("--class_ks", default="1,2,5")
    ap.add_argument("--all_ns", default="9,25,100")
    ap.add_argument("--classes_per_page", type=int, default=100)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    ds = ImageNet64(args.data_root, args.split)
    rows = read_scores(args.scores)
    print(f"[topk] {len(rows)} scores")
    ends = {"major": sorted(rows, key=lambda r: -r["score"]), "minor": sorted(rows, key=lambda r: r["score"])}

    # all images
    for n in [int(v) for v in args.all_ns.split(",") if v]:
        side = int(round(n ** 0.5))
        for end, order in ends.items():
            top = order[:n]
            grid([ds.image(r["id"]) for r in top], ncol=side).save(os.path.join(args.out, f"all_top{n}_{end}.png"))
            write_csv(os.path.join(args.out, f"all_top{n}_{end}.csv"), ["rank", "id", "label", "score"],
                      [(i + 1, r["id"], r["label"], r["score"]) for i, r in enumerate(top)])

    # per class
    by_class = {}
    for r in rows:
        by_class.setdefault(r["label"], []).append(r)
    labels = sorted(by_class)
    for k in [int(v) for v in args.class_ks.split(",") if v]:
        for end in ends:
            sign = -1.0 if end == "major" else 1.0
            csv_rows = []
            for p in range(0, len(labels), args.classes_per_page):
                page = labels[p:p + args.classes_per_page]
                images = []
                for lab in page:
                    top = sorted(by_class[lab], key=lambda r: sign * r["score"])[:k]
                    csv_rows.extend((lab, i + 1, r["id"], r["score"]) for i, r in enumerate(top))
                    ims = [ds.image(r["id"]) for r in top]
                    ims += [np.full((3, ds.side, ds.side), 255, dtype=np.uint8)] * (k - len(ims))
                    images.extend(ims)
                name = f"class_top{k}_{end}_p{p // args.classes_per_page}.png"
                grid(images, ncol=k).save(os.path.join(args.out, name))
            write_csv(os.path.join(args.out, f"class_top{k}_{end}.csv"), ["class", "rank", "id", "score"], csv_rows)
    print(f"[topk] written to {args.out}")


if __name__ == "__main__":
    main()
