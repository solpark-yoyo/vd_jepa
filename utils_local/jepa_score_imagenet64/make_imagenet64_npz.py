"""HF parquet of Downsampled ImageNet 64x64 (ChocolateDave/imagenet-64 = Chrabaszcz et al. 2017) -> the original batch files.

  datasets/ori/imagenet64_hf/data/{train-*,val-*}.parquet   image: struct<bytes (PNG 64x64 RGB), path>, label: int64 0..999
  -> datasets/ori/imagenet64/train_data_batch_1..10.npz + val_data.npz
     data   uint8 [N, 12288]  planar RGB (R 4096, G 4096, B 4096), as in the original batch files
     labels int64 [N]         1..1000 (= parquet label + 1), as in the original files (imagenet64.py subtracts 1)
Train rows are cut into batches of --batch_rows (128116 = original batch size; the last batch takes the rest).
Rows keep the parquet order (files sorted by name), so "<file stem>:<row>" ids are stable but do not match the original files.
Needs numpy, Pillow, pyarrow only (any python that has them). Resume: a finished output file is skipped;
an unfinished one is rewritten (written as _tmp_<name>.npz, then renamed).

  python utils_local/jepa_score_imagenet64/make_imagenet64_npz.py --src datasets/ori/imagenet64_hf --out datasets/ori/imagenet64
"""
import argparse
import glob
import io
import os
import time

import numpy as np
import pyarrow.parquet as pq
from PIL import Image

SIDE = 64
ROW = 3 * SIDE * SIDE


def find_files(src):
    files = {"train": [], "val": []}
    for p in sorted(glob.glob(os.path.join(src, "**", "*.parquet"), recursive=True)):
        b = os.path.basename(p).lower()
        if b.startswith("train"):
            files["train"].append(p)
        elif b.startswith("val"):
            files["val"].append(p)
    return files


def scan_labels(files, label_col):
    """Row count per file and all labels (no image bytes are read)."""
    counts, labels = [], []
    for p in files:
        pf = pq.ParquetFile(p)
        counts.append(pf.metadata.num_rows)
        labels.append(pf.read(columns=[label_col]).column(0).to_numpy())
    return counts, np.concatenate(labels).astype(np.int64)


def iter_rows(files, image_col, label_col, start, stop):
    """(image bytes, label) for global rows [start, stop); row groups outside the range are not read."""
    row = 0
    for p in files:
        pf = pq.ParquetFile(p)
        for g in range(pf.num_row_groups):
            n = pf.metadata.row_group(g).num_rows
            if row + n <= start or row >= stop:
                row += n
                continue
            t = pf.read_row_group(g, columns=[image_col, label_col])
            img = t.column(image_col).combine_chunks()
            if hasattr(img, "field"):           # struct<bytes, path>
                img = img.field("bytes")
            img, lab = img.to_pylist(), t.column(label_col).to_pylist()
            for i in range(n):
                if start <= row < stop:
                    yield img[i], lab[i]
                row += 1


def decode(b):
    a = np.asarray(Image.open(io.BytesIO(b)).convert("RGB"))
    if a.shape != (SIDE, SIDE, 3):
        raise ValueError(f"image is {a.shape}, expected ({SIDE}, {SIDE}, 3)")
    return a.transpose(2, 0, 1).reshape(ROW)   # HWC -> CHW -> planar row


def convert(files, names, bounds, out, image_col, label_col, offset):
    for name, b0, b1 in zip(names, bounds[:-1], bounds[1:]):
        final, tmp = os.path.join(out, name + ".npz"), os.path.join(out, "_tmp_" + name + ".npz")
        if os.path.exists(final):
            print(f"[skip] {final} exists", flush=True)
            continue
        t0 = time.time()
        data = np.empty((b1 - b0, ROW), dtype=np.uint8)
        labels = np.empty(b1 - b0, dtype=np.int64)
        j = 0
        for b, lab in iter_rows(files, image_col, label_col, b0, b1):
            data[j], labels[j] = decode(b), lab + offset
            j += 1
            if j % 20000 == 0:
                print(f"  {name}: {j}/{b1 - b0}  {(time.time() - t0) / j * 1e3:.2f} ms/img", flush=True)
        assert j == b1 - b0, f"{name}: got {j} rows, expected {b1 - b0}"
        with open(tmp, "wb") as f:
            np.savez(f, data=data, labels=labels)
        os.replace(tmp, final)
        print(f"[done] {final}  rows {j}  labels {labels.min()}..{labels.max()}  {time.time() - t0:.0f}s", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--src", required=True, help="folder holding the HF parquet files (searched recursively)")
    ap.add_argument("--out", required=True, help="output folder: train_data_batch_K.npz, val_data.npz")
    ap.add_argument("--splits", default="train,val")
    ap.add_argument("--batch_rows", type=int, default=128116, help="train rows per batch file (original: 128116)")
    ap.add_argument("--image_col", default="image")
    ap.add_argument("--label_col", default="label")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    files = find_files(args.src)
    for split in args.splits.split(","):
        if not files[split]:
            raise FileNotFoundError(f"no {split}-*.parquet under {args.src}")
        counts, labels = scan_labels(files[split], args.label_col)
        total, lo, hi = int(sum(counts)), int(labels.min()), int(labels.max())
        if lo not in (0, 1) or hi > lo + 999:
            raise ValueError(f"{split}: labels {lo}..{hi}, expected 0..999 or 1..1000")
        offset = 1 - lo
        if split == "train":
            nb = max(1, total // args.batch_rows)
            bounds = [k * args.batch_rows for k in range(nb)] + [total]
            names = [f"train_data_batch_{k + 1}" for k in range(nb)]
        else:
            bounds, names = [0, total], ["val_data"]
        per_class = np.bincount(labels - lo, minlength=1000)
        print(f"[{split}] {len(files[split])} files, {total} rows, labels {lo}..{hi} (+{offset}), "
              f"per class {per_class.min()}..{per_class.max()} -> {len(names)} files of {np.diff(bounds).tolist()} rows", flush=True)
        convert(files[split], names, bounds, args.out, args.image_col, args.label_col, offset)


if __name__ == "__main__":
    main()
