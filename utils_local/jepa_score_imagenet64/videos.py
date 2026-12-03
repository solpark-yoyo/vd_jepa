"""Video clips as uint8 frame tensors (PyAV; the server has no ffmpeg binary).

Items are addressed by the file name relative to the root (resume key).
"""
import os

import numpy as np
import torch

VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi")


def list_videos(root):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith(VIDEO_EXT):
                out.append(os.path.relpath(os.path.join(dp, fn), root))
    return sorted(out)


def read_clip(path, num_frames, stride=1, start=0):
    """Decode frames start, start+stride, ... (num_frames of them) -> uint8 tensor [T, 3, h, w].
    If the video is shorter, the last frame is repeated."""
    import av

    wanted = set(range(start, start + num_frames * stride, stride))
    frames = []
    with av.open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                frames.append(frame.to_ndarray(format="rgb24"))
            if i >= start + (num_frames - 1) * stride:
                break
    if not frames:
        raise RuntimeError(f"no frames decoded: {path}")
    while len(frames) < num_frames:
        frames.append(frames[-1])
    arr = np.stack(frames)  # [T, h, w, 3]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


class Videos:
    """Clips under a root dir: items() yields (item_id, label=None); clip(item_id) -> uint8 [T, 3, h, w]."""

    def __init__(self, root, num_frames=16, stride=1, start=0):
        self.root = root
        self.names = list_videos(root)
        self.num_frames, self.stride, self.start = num_frames, stride, start
        if not self.names:
            raise FileNotFoundError(f"no videos under {root}")

    def index(self):
        return [(n, -1) for n in self.names]

    def label(self, item_id):
        return -1

    def clip(self, item_id):
        return read_clip(os.path.join(self.root, item_id), self.num_frames, self.stride, self.start)
