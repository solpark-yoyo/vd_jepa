"""Video clips as uint8 RGB frame tensors (PyAV; the server has no ffmpeg binary). The colours follow the stream's
own matrix and range tags (to_rgb), the same with every PyAV version.

Frame choice = the V-JEPA 2 pretraining loader (facebookresearch/vjepa2 src/datasets/video_dataset.py, fps mode):
  fstp = ceil(native fps) // fps ; clip_len = T * fstp ; indices = linspace(start, start + clip_len, T) clipped to the window.
The official loader takes a random window; here the window is fixed (center or start) so a rerun gives the same frames.
Items are addressed by the file name relative to the root (resume key).

  python -m utils_local.jepa_score.videos --data_root <folder> [--list <csv>] [--json_out <json>] [--verbose 1]
      census of the clips before a measurement (decodes one frame of each, measures nothing): missing and unreadable
      files, clips shorter than one window, pixel formats (10-bit), colour tags, codecs, sizes.
"""
import argparse
import collections
import csv
import hashlib
import io
import json
import math
import os
import sys

import numpy as np
import torch

VIDEO_EXT = (".mp4", ".mkv", ".mov", ".webm", ".avi")
TRANSFORMS = ("none", "reverse", "shuffle", "freeze", "hflip")
RGB = "tagged"  # name of to_rgb() below; a part of "preprocess" in condition.json (measure.py)
_SWS_CS = {1: "ITU709", 4: "FCC", 7: "SMPTE240M", 9: 9, 10: 9}  # a frame's AVColorSpace -> libswscale's SWS_CS_* (PyAV name or number)


def _open(path):
    """av.open with PyAV's Python log callback off (PyAV's own default).
    torchvision turns that callback on when it is imported (av.logging.set_level(ERROR)). With it on, a decoder
    worker thread that logs waits for the GIL while the main thread holds the GIL and waits for that worker inside
    avcodec_free_context, and the process stops at 0 % CPU (seen in the tests). Set before every open because an
    import of torchvision later in the process would turn it on again."""
    import av

    try:
        av.logging.set_level(None)  # no Python callback at all
    except Exception:  # older PyAV has no None level: FFmpeg's own callback prints from C and needs no GIL
        av.logging.restore_default_callback()
    return av.open(path)


def to_rgb(frame):
    """Decoded frame -> uint8 [h, w, 3] with the YCbCr matrix and range its stream is tagged with (no tag: BT.601,
    limited range). That is FFmpeg's own conversion, and so what decord (the loader V-JEPA 2 was trained with) gives.
    PyAV's default depends on its version: 15 ignores the matrix tag (BT.601 for every stream; an HD clip tagged
    bt709 then gets other colours: 85 % of the values, up to 40 levels), 17 uses it. With the source matrix and range
    named, both give the same bytes for 8-bit streams (tried: H.264 4:2:0 / 4:2:2 / 4:4:4 with and without tags,
    full range, VP9, MPEG-4, MJPEG). A 10-bit stream gets the same matrix, but the two versions interpolate its
    chroma differently. The destination matrix is not used for an RGB output; it only has to differ from the
    source one, because PyAV 15 sets the conversion up only then."""
    fmt = frame.format
    if fmt.is_rgb or len(fmt.components) < 3:  # RGB, palette or gray stream: no matrix to choose
        return frame.to_ndarray(format="rgb24")
    src = _SWS_CS.get(int(frame.colorspace), "ITU601")
    full = fmt.name.startswith("yuvj") or int(frame.color_range) == 2
    return frame.to_ndarray(format="rgb24", src_colorspace=src, dst_colorspace="ITU601" if src == "ITU709" else "ITU709",
                            src_color_range="JPEG" if full else "MPEG", dst_color_range="JPEG")


def list_videos(root):
    out = []
    for dp, _, fns in os.walk(root):
        for fn in fns:
            if fn.lower().endswith(VIDEO_EXT):
                out.append(os.path.relpath(os.path.join(dp, fn), root))
    return sorted(out)


def probe(path):
    """-> dict(n_frames, fps, height, width). n_frames = the frame count the container stores; when it stores none,
    the frames the decoder gives (decoded to the end, flush included). Not the packet count: a packet may hold no
    frame or several (2026-11-17 Codex r1; all 2574 videos of datasets/ and workdir/ then had a stored count, so no
    measured value changes)."""
    with _open(path) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        n = int(stream.frames or 0)
        if n <= 0:
            stream.thread_type = "AUTO"
            n = sum(1 for _ in container.decode(stream))
        return {"n_frames": n, "fps": float(rate) if rate else 0.0,
                "height": int(stream.height), "width": int(stream.width)}


def frame_step(native_fps, fps=4.0, stride=0):
    """Native frames between sampled frames: `stride` when given, else ceil(native fps) // fps (official), at least 1."""
    if stride and stride > 0:
        return int(stride)
    return max(1, int(math.ceil(native_fps) // fps))


def clip_indices(n_frames, native_fps, T, fps=4.0, stride=0, window="center"):
    """-> (indices [T] int64, fstp, short). short = the video has no more than T * fstp frames:
    then, like the official loader, frames are spread over the whole video and the last one is repeated."""
    fstp = frame_step(native_fps, fps, stride)
    clip_len = int(T * fstp)
    if n_frames > clip_len:
        start = (n_frames - clip_len) // 2 if window == "center" else 0
        idx = np.linspace(start, start + clip_len, num=T)
        return np.clip(idx, start, start + clip_len - 1).astype(np.int64), fstp, False
    k = min(T, n_frames // fstp)
    idx = np.concatenate((np.linspace(0, n_frames, num=k), np.ones(T - k) * n_frames))
    return np.clip(idx, 0, n_frames - 1).astype(np.int64), fstp, True


def read_frames(path, indices, info=None):
    """Decode the frames at `indices` (any order, repeats allowed) -> uint8 tensor [T, 3, h, w] in that order.
    If the stream ends early, the last decoded frame of `indices` fills the rest.
    info: dict that receives "frames" = the native index each output frame really is (a filled frame gets the index of
    the frame that filled it) and "eof_filled" = how many outputs were filled that way."""
    wanted = set(int(i) for i in indices)
    last = max(wanted)
    got = {}
    with _open(path) as container:
        stream = container.streams.video[0]
        stream.thread_type = "AUTO"  # frame threads: 1080p decode uses every core
        for i, frame in enumerate(container.decode(stream)):
            if i in wanted:
                got[i] = to_rgb(frame)
            if i >= last:
                break
    if not got:
        raise RuntimeError(f"no frames decoded: {path}")
    t_last = max(got)
    real = [int(i) if int(i) in got else t_last for i in indices]
    if info is not None:
        info.update(frames=real, eof_filled=sum(1 for i in indices if int(i) not in got))
    arr = np.stack([got[i] for i in real])  # [T, h, w, 3]
    return torch.from_numpy(arr).permute(0, 3, 1, 2).contiguous()


def cogvideox_train_frames(n, train_T):
    """CogVideoX 학습이 쓰는 원본 frame 번호 (lora_train/cogvideox.py frame_indices = VideoREPA 공식 dataset 규칙)."""
    if n < train_T:
        return list(range(n)) + [n - 1] * (train_T - n)
    return list(range(0, n, n // train_T))[:train_T]


def train_clip_indices(n_frames, train_T, T, stride=1, window="start"):
    """학습 frame 열 안에서 T 장을 고름: 학습 frame 의 위치 start + i·stride (window start = 0, center = 가운데). → 원본 frame 번호 [T] int64."""
    train = cogvideox_train_frames(n_frames, train_T)
    step = max(1, int(stride))
    span = (T - 1) * step + 1
    if span > train_T:
        raise ValueError(f"학습 frame {train_T} 장 안에 T {T} · stride {step} 가 들어가지 않음")
    start = (train_T - span) // 2 if window == "center" else 0
    return np.array([train[start + i * step] for i in range(T)], dtype=np.int64)


def count_decoded(path):
    """실제로 decode 되는 frame 수 (학습 쪽 read_clip 과 같은 기준; container 의 frame 수는 다를 수 있음)."""
    import av
    with av.open(path) as c:
        return sum(1 for _ in c.decode(video=0))


def read_clip(path, T, fps=4.0, stride=0, window="center", train_T=0):
    """-> (frames uint8 [T, 3, h, w], meta dict: n_frames, native_fps, height, width, fstp, short, frames, eof_filled).
    frames = the native index of every frame the clip really holds: the planned index, or, when the stream ended before
    it (fewer frames than the container said), the index of the frame that filled it = the last decoded one of the plan
    (eof_filled = how many; 0 normally).
    Before 2026-11-17 "frames" held the planned indices even then (the pixels were the same; only the record differed)."""
    info = probe(path)
    if train_T:                                         # CogVideoX: 학습이 보는 frame 안에서 잼 (사용자 지정 2026-11-18)
        n = count_decoded(path)
        idx, fstp, short = train_clip_indices(n, train_T, T, stride or 1, window), int(stride or 1), n < train_T
    else:
        idx, fstp, short = clip_indices(info["n_frames"], info["fps"], T, fps, stride, window)
    got = {}
    frames = read_frames(path, idx, info=got)
    return frames, {"n_frames": info["n_frames"], "native_fps": round(info["fps"], 4), "height": info["height"],
                    "width": info["width"], "fstp": fstp, "short": int(short), "frames": got["frames"],
                    "eof_filled": got["eof_filled"]}


def transform_order(T, kind, key=""):
    """Positions (into the T sampled frames) that the model gets, in order.
    reverse: last frame first.  shuffle: a fixed random order from `key` (never the original or the reversed order;
    T = 2 has only those two, so it is reversed).  freeze: the middle frame T times (a still video).
    hflip / none: unchanged order (hflip mirrors every frame left-right: a control that keeps the dynamics)."""
    ident = list(range(T))
    if kind in ("none", "hflip"):
        return ident
    if kind == "reverse":
        return ident[::-1]
    if kind == "freeze":
        return [T // 2] * T
    if kind == "shuffle":
        if T < 3:
            return ident[::-1]
        rng = np.random.default_rng(int(hashlib.sha256(key.encode()).hexdigest()[:16], 16))
        while True:
            perm = rng.permutation(T).tolist()
            if perm != ident and perm != ident[::-1]:
                return perm
    raise ValueError(kind)


def apply_transform(frames, kind, key=""):
    """frames [T, 3, h, w] -> (transformed frames, order). Only the time order (or the mirror) changes, no pixel value."""
    order = transform_order(frames.shape[0], kind, key)
    out = frames[order]
    if kind == "hflip":
        out = out.flip(-1)
    return out.contiguous(), order


def low_level_stats(u8):
    """Cheap pixel statistics of the clip the model saw (uint8 [T, 3, H, W]), to check what a score may simply follow:
    png_bpp    lossless PNG bits per pixel, mean over frames (input complexity, as in Serra et al. 2020)
    frame_diff mean |frame t - frame t-1| on the 0-255 scale (amount of change between sampled frames; 0 for T = 1)
    grad_mag   mean |dx| + |dy| of the luma (spatial detail)
    luma       mean luma (brightness)"""
    from PIL import Image

    T, _, H, W = u8.shape
    n_bytes = 0
    for t in range(T):
        buf = io.BytesIO()
        Image.fromarray(u8[t].permute(1, 2, 0).numpy()).save(buf, format="PNG")
        n_bytes += buf.tell()
    x = u8.float()
    luma = 0.299 * x[:, 0] + 0.587 * x[:, 1] + 0.114 * x[:, 2]  # [T, H, W]
    grad = (luma[:, :, 1:] - luma[:, :, :-1]).abs().mean() + (luma[:, 1:, :] - luma[:, :-1, :]).abs().mean()
    diff = (x[1:] - x[:-1]).abs().mean() if T > 1 else torch.tensor(0.0)
    return {"png_bpp": round(8.0 * n_bytes / (T * H * W), 4), "frame_diff": round(float(diff), 4),
            "grad_mag": round(float(grad), 4), "luma": round(float(luma.mean()), 3)}


def describe(path):
    """-> facts of the stream and of its first decoded frame (the tags to_rgb reads)."""
    with _open(path) as container:
        stream = container.streams.video[0]
        rate = stream.average_rate or stream.guessed_rate or stream.base_rate
        frame = next(container.decode(stream))
        fmt = frame.format
        return {"codec": stream.codec_context.name, "pix_fmt": fmt.name, "bits": max(c.bits for c in fmt.components),
                "colorspace": int(frame.colorspace), "color_range": int(frame.color_range),
                "height": int(frame.height), "width": int(frame.width), "fps": float(rate) if rate else 0.0}


def census(data_root, names, T=16, fps=4.0, stride=0, verbose=False):
    """One look at every clip of `names` (relative to data_root). -> summary dict; `short` = no more than T * fstp
    frames (the window then repeats frames), `ten_bit` = more than 8 bits per sample (see to_rgb)."""
    hist = {k: collections.Counter() for k in ("codec", "pix_fmt", "colorspace", "color_range", "size", "fps")}
    missing, unreadable, short, ten_bit = [], [], [], []
    for name in names:
        path = os.path.join(data_root, name)
        if not os.path.isfile(path):
            missing.append(name)
            continue
        try:
            d = {**describe(path), "n_frames": probe(path)["n_frames"]}
        except Exception as e:  # noqa: BLE001 - any decoding error makes the clip unreadable
            unreadable.append({"id": name, "error": f"{type(e).__name__}: {e}"[:200]})
            continue
        if d["n_frames"] <= T * frame_step(d["fps"], fps, stride):
            short.append(name)
        d["size"], d["fps"] = f"{d['width']}x{d['height']}", round(d["fps"], 3)
        for k in hist:
            hist[k][str(d[k])] += 1
        if d["bits"] > 8:
            ten_bit.append(name)
        if verbose:
            print(f"[census] {name} {d['codec']} {d['pix_fmt']} colorspace {d['colorspace']} range {d['color_range']} "
                  f"{d['size']} {d['fps']} fps {d['n_frames']} frames", flush=True)
    return {"data_root": data_root, "n": len(names), "n_missing": len(missing), "n_unreadable": len(unreadable),
            "n_short": len(short), "n_ten_bit": len(ten_bit), "T": T, "fps": fps, "missing": missing[:50],
            "unreadable": unreadable[:50], "short": short[:50], "ten_bit": ten_bit[:50],
            **{k: dict(v.most_common(20)) for k, v in hist.items()}}


def main(argv=None):
    ap = argparse.ArgumentParser(description="census of the clips of a folder or of a list (decodes one frame each)")
    ap.add_argument("--data_root", required=True)
    ap.add_argument("--list", default="", help="csv with a 'video' column (as measure.py); empty = every video below data_root")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--T", type=int, default=16)
    ap.add_argument("--fps", type=float, default=4.0)
    ap.add_argument("--stride", type=int, default=0)
    ap.add_argument("--json_out", default="")
    ap.add_argument("--verbose", type=int, default=0)
    a = ap.parse_args(argv)
    if a.list:
        with open(a.list, newline="") as f:
            names = [row["video"] for row in csv.DictReader(f)]
    else:
        names = list_videos(a.data_root)
    names = names[:a.limit] if a.limit else names
    res = census(a.data_root, names, a.T, a.fps, a.stride, bool(a.verbose))
    print(f"[census] {res['n']} clips in the list: missing {res['n_missing']}, unreadable {res['n_unreadable']}, shorter than "
          f"one window (T={a.T}) {res['n_short']}, more than 8 bits {res['n_ten_bit']}")
    for k in ("codec", "pix_fmt", "colorspace", "color_range", "size", "fps"):
        print(f"[census] {k}: {res[k]}")
    print("[census] colorspace 1 = bt709, 2 = no tag, 5 / 6 = bt601; color_range 1 = limited, 2 = full, 0 = no tag")
    if a.json_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.json_out)), exist_ok=True)
        with open(a.json_out + ".tmp", "w") as f:
            json.dump(res, f, indent=1)
        os.replace(a.json_out + ".tmp", a.json_out)
    return 0 if res["n"] else 2


if __name__ == "__main__":
    sys.exit(main())
