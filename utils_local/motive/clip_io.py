"""영상 clip 읽기 (motive 공용; latents·flow 가 같은 frame 을 씀).

load_clip(path, T, fps, H, W) → uint8 [T, 3, H, W] 또는 None (frame 이 모자람).
  fps 재표집: 출력 k 번째 frame = 원 영상의 decode 순서 index round(k·src_fps/fps) (반올림은 half-up, Fraction 으로 정확히;
  src_fps = stream.average_rate, 없으면 guessed_rate, 그것도 없으면 fps 와 같다고 봄).
  공간: 짧은 변 기준 bilinear antialias resize + 가운데 crop (aux_data.read_clip 과 같은 식) → round → uint8.
  resize 는 frame 16 장씩 (1080p 81 frame 을 한 번에 float 로 올리면 2 GB) — frame 마다 독립이라 결과는 같음.
"""
import math
from fractions import Fraction

import numpy as np
import torch
import torch.nn.functional as F

PREP = ("motive clip_io v1: frame k = decode index floor(k*src_fps/fps + 1/2) (src_fps = average_rate); "
        "short-side bilinear antialias resize + center crop; round → uint8")


def src_indices(T, src_fps, fps):
    """출력 frame k (0..T-1) → 원 영상 index (half-up 반올림)."""
    r = Fraction(src_fps) / Fraction(fps)
    return [math.floor(k * r + Fraction(1, 2)) for k in range(T)]


def resize_crop(x, H, W):
    """x float [n, 3, h, w] → [n, 3, H, W] (짧은 변 resize + 가운데 crop; aux_data.read_clip 과 같은 식)."""
    h, w = x.shape[-2:]
    s = max(H / h, W / w)
    nh, nw = max(H, round(h * s)), max(W, round(w * s))
    x = F.interpolate(x, size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    t, l = (nh - H) // 2, (nw - W) // 2
    return x[..., t:t + H, l:l + W]


def _rate(stream, fps):
    for r in (stream.average_rate, getattr(stream, "guessed_rate", None)):
        if r is not None and float(r) > 0:
            return Fraction(r.numerator, r.denominator) if hasattr(r, "numerator") else Fraction(r)
    return Fraction(fps)


def load_clip(path, T=81, fps=16, H=480, W=832, chunk=16):
    import av
    with av.open(path) as c:
        st = c.streams.video[0]
        st.thread_type = "AUTO"
        idx = src_indices(T, _rate(st, fps), fps)
        need = {}
        for k, i in enumerate(idx):
            need.setdefault(i, []).append(k)
        last, got = idx[-1], {}
        for j, f in enumerate(c.decode(st)):
            if j in need:
                got[j] = f.to_ndarray(format="rgb24")
            if j >= last:
                break
    if last not in got:
        return None
    out = torch.empty(T, 3, H, W, dtype=torch.uint8)
    for s in range(0, T, chunk):
        fr = np.stack([got[idx[k]] for k in range(s, min(T, s + chunk))])
        x = torch.from_numpy(fr).permute(0, 3, 1, 2).float()
        out[s:s + len(fr)] = resize_crop(x, H, W).round().clamp(0, 255).to(torch.uint8)
    return out
