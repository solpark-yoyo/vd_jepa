"""Measure JEPA-SCORE (V-JEPA 2) of every item of a dataset, in batches, resumable.

  python -m utils_local.jepa_score_imagenet64.measure --data imagenet64 --data_root datasets/imagenet64 --split val \
      --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out <out_dir>
  python -m utils_local.jepa_score_imagenet64.measure --data videos --data_root <dir of mp4> --T 16 ...

Writes one JSON line per item to <out>/scores.jsonl: {"id", "label", "score"} (label -1 for videos),
flushed after every batch. Rerunning skips ids already in the file (an interrupted last line is ignored).
"""
import argparse
import json
import os
import time

import torch

from . import vjepa2_score as V
from .imagenet64 import ImageNet64
from .videos import Videos


def read_done(path):
    done = set()
    if os.path.exists(path):
        with open(path) as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    done.add(json.loads(line)["id"])
                except (json.JSONDecodeError, KeyError):  # partial last line from an interrupted run
                    pass
    return done


def select(ds, num_per_class, limit):
    """Deterministic subset: first `num_per_class` items of every class (file order), then at most `limit`."""
    count = {}
    chosen = []
    for item_id, label in ds.index():
        if num_per_class and count.get(label, 0) >= num_per_class:
            continue
        count[label] = count.get(label, 0) + 1
        chosen.append(item_id)
        if limit and len(chosen) >= limit:
            break
    return chosen


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="imagenet64", choices=["imagenet64", "videos"])
    ap.add_argument("--data_root", required=True, help="imagenet64: dir with train_data_batch_* / val_data; videos: dir of clips")
    ap.add_argument("--split", default="val", choices=["train", "val"], help="imagenet64 only")
    ap.add_argument("--model_key", required=True, help="local V-JEPA 2 checkpoint dir (HF format)")
    ap.add_argument("--out", required=True, help="output dir; scores go to <out>/scores.jsonl")
    ap.add_argument("--T", type=int, default=1, help="frames per clip (images: 1; videos: e.g. 16)")
    ap.add_argument("--stride", type=int, default=1, help="videos: frame stride")
    ap.add_argument("--batch_size", type=int, default=4)
    ap.add_argument("--jac_chunk", type=int, default=16, help="output dims per vectorized backward (0 = one per backward)")
    ap.add_argument("--svd", default="auto", choices=["auto", "direct", "gram"])
    ap.add_argument("--eps", type=float, default=1e-6)
    ap.add_argument("--num_per_class", type=int, default=0, help="0 = all items")
    ap.add_argument("--limit", type=int, default=0, help="0 = no limit")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    out_path = os.path.join(args.out, "scores.jsonl")
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    if args.data == "imagenet64":
        ds = ImageNet64(args.data_root, args.split)
    else:
        ds = Videos(args.data_root, num_frames=args.T, stride=args.stride)
    todo = select(ds, args.num_per_class, args.limit)
    done = read_done(out_path)
    todo = [i for i in todo if i not in done]
    print(f"[measure] {len(done)} done, {len(todo)} to do -> {out_path}", flush=True)
    if not todo:
        return

    device = torch.device(args.device)
    model = V.load_vjepa2(args.model_key, device)
    crop = model.config.crop_size
    print(f"[measure] model {args.model_key} crop {crop} K {model.config.hidden_size} T {args.T}", flush=True)

    if os.path.exists(out_path) and os.path.getsize(out_path) > 0:
        with open(out_path, "rb") as f:
            f.seek(-1, os.SEEK_END)
            tail = f.read(1)
        if tail != b"\n":  # interrupted mid-line: close that line before appending
            with open(out_path, "a") as f:
                f.write("\n")

    t0 = time.time()
    n_done = 0
    with open(out_path, "a") as f:
        for s in range(0, len(todo), args.batch_size):
            ids = todo[s:s + args.batch_size]
            clips = [ds.clip(i) for i in ids]  # uint8 [T, 3, h, w]
            if args.data == "imagenet64":
                clips = [c.expand(args.T, -1, -1, -1) for c in clips]
            x = torch.stack(clips).to(device)  # [B, T, 3, h, w]
            x = V.preprocess(x, crop)
            score, _ = V.jepa_score(model, x, chunk=args.jac_chunk, eps=args.eps, svd=args.svd)
            for k, i in enumerate(ids):
                f.write(json.dumps({"id": i, "label": ds.label(i), "score": float(score[k])}) + "\n")
            f.flush()
            n_done += len(ids)
            el = time.time() - t0
            print(f"[measure] {n_done}/{len(todo)}  {el / n_done:.2f} s/item  elapsed {el / 60:.1f} min", flush=True)
    print(f"[Done] {out_path}")


if __name__ == "__main__":
    main()
