"""ImageNet64 (downsampled ImageNet, 64x64) reader.

Accepts the official batch files (train_data_batch_1 .. train_data_batch_10, val_data),
either .npz or the older pickled format. Each batch holds
  data   : uint8 [N, 3*64*64], planar RGB (R 4096, G 4096, B 4096)
  labels : int   [N], 1..1000
Items are addressed as "<batch file stem>:<row index>" so a score file can be resumed.
"""
import os
import pickle
import numpy as np


def _load_batch(path):
    if path.endswith(".npz") or path.endswith(".npy"):
        d = np.load(path, allow_pickle=True)
        if hasattr(d, "files"):
            return d["data"], d["labels"]
        d = d.item()
        return d["data"], d["labels"]
    with open(path, "rb") as f:
        d = pickle.load(f)
    return d["data"], d["labels"]


def list_batches(root, split):
    names = sorted(os.listdir(root))
    if split == "train":
        names = [n for n in names if n.startswith("train_data_batch")]
        names.sort(key=lambda n: int("".join(ch for ch in n.split("batch")[-1] if ch.isdigit()) or 0))
    else:
        names = [n for n in names if n.startswith("val_data")]
    if not names:
        raise FileNotFoundError(f"no {split} batch files under {root}")
    return [os.path.join(root, n) for n in names]


class ImageNet64:
    """Iterates (item_id, label0, image uint8 [3, 64, 64]) over all batch files."""

    def __init__(self, root, split="val", side=64):
        self.paths = list_batches(root, split)
        self.side = side
        self._cache = (None, None, None)
        self._labels = {}

    def _batch(self, path):
        if self._cache[0] != path:
            data, labels = _load_batch(path)
            self._cache = (path, data, np.asarray(labels).astype(np.int64) - 1)
        return self._cache[1], self._cache[2]

    @staticmethod
    def stem(path):
        return os.path.basename(path).split(".")[0]

    def items(self):
        for path in self.paths:
            data, labels = self._batch(path)
            st = self.stem(path)
            for i in range(data.shape[0]):
                yield f"{st}:{i}", int(labels[i]), data[i].reshape(3, self.side, self.side)

    def index(self):
        """(item_id, label0) for every image, without decoding pixels."""
        out = []
        for path in self.paths:
            _, labels = self._batch(path)
            st = self.stem(path)
            out.extend((f"{st}:{i}", int(labels[i])) for i in range(labels.shape[0]))
        self._labels = dict(out)
        return out

    def label(self, item_id):
        if not self._labels:
            self.index()
        return self._labels[item_id]

    def image(self, item_id):
        st, i = item_id.rsplit(":", 1)
        path = next(p for p in self.paths if self.stem(p) == st)
        data, _ = self._batch(path)
        return data[int(i)].reshape(3, self.side, self.side)

    def clip(self, item_id):
        """uint8 tensor [T=1, 3, side, side] (the model repeats one frame to a tubelet)."""
        import torch
        return torch.from_numpy(self.image(item_id).copy()).unsqueeze(0)
