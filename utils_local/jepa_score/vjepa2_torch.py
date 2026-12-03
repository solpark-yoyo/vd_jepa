"""V-JEPA 2 encoder and video preprocessing in plain torch (transformers and torchvision are not needed).

The offline run image has transformers 4.49.0, and VJEPA2Model / VJEPA2VideoProcessor exist only from 4.53, so the
score code does not depend on them. This file repeats the operations of transformers 4.57.6
(models/vjepa2/modeling_vjepa2.py, models/vjepa2/video_processing_vjepa2.py, integrations/sdpa_attention.py) with the
same torch calls in the same order, and its module names are the official state-dict keys: the official checkpoint
loads strictly and the encoder output is the same tensor as the official class gives on the same machine.
Preprocessing is the official one with one thing fixed: the resize always runs on the uint8 frames themselves.
torchvision (which the official class calls) does that only on some CPUs: 0.20 when torch reports "AVX2" but not
"AVX512", 0.24 on both; elsewhere it resizes in float and rounds, and 10-18 % of the pixels come out one level off.
The uint8 resize gives the same bytes on every CPU and torch version tried (2.5.1, 2.9.0; no AVX, AVX2, AVX512), so
a clip gets the same model input on the online server and in the offline image.
  checked by  tests/test_jepa_video.py  (random weights; the comparison runs when the installed transformers has the classes)
              python -m utils_local.jepa_score.vjepa2_torch --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256
              the same with  --video <file> --ref_out a.npz  in one environment and  --video <file> --ref a.npz  in another:
              decoding, model input and embedding of that clip in the two environments
              (--device cuda runs the encoder on the GPU; --json_out writes the printed numbers as json)
Checkpoint folder (HF format): config.json, model.safetensors (only encoder.* is read: JEPA-SCORE does not use the
predictor), video_preprocessor_config.json (optional).
Inference only: dropout and drop path of the training code are left out (the identity in eval mode).
"""
import argparse
import contextlib
import hashlib
import json
import os
import sys
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn

# the encoder's fields of VJEPA2Config with their defaults
CONFIG_DEFAULTS = dict(patch_size=16, crop_size=256, frames_per_clip=64, tubelet_size=2, hidden_size=1024, in_chans=3,
                       num_attention_heads=16, num_hidden_layers=24, mlp_ratio=4.0, layer_norm_eps=1e-6, qkv_bias=True,
                       hidden_act="gelu")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
RESIZE = "uint8"  # name of the resize of VideoPreprocess; a part of "preprocess" in condition.json (measure.py)


def make_config(**kw):
    """Config of the encoder from the keys of a config.json (other keys, e.g. the predictor's, are ignored)."""
    if kw.get("model_type", "vjepa2") != "vjepa2":
        raise ValueError(f"model_type {kw['model_type']!r} is not vjepa2")
    cfg = SimpleNamespace(**{k: kw.get(k, v) for k, v in CONFIG_DEFAULTS.items()})
    if cfg.hidden_act != "gelu":
        raise ValueError(f"hidden_act {cfg.hidden_act!r}: only gelu is written here")
    if cfg.hidden_size % cfg.num_attention_heads != 0:
        raise ValueError(f"hidden size {cfg.hidden_size} is not a multiple of the number of heads {cfg.num_attention_heads}")
    return cfg


def read_config(model_key):
    with open(os.path.join(model_key, "config.json")) as f:
        return make_config(**json.load(f))


def rotate_queries_or_keys(x, pos):
    """The official function, line by line. The D/2 angles are tiled over the D dims (not repeated pair by pair); the
    released weights were trained with exactly this (NOTE in facebookresearch/vjepa2 src/models/utils/modules.py)."""
    B, num_heads, N, D = x.size()
    omega = torch.arange(D // 2, dtype=x.dtype, device=x.device)
    omega /= D / 2.0
    omega = 1.0 / 10000**omega  # (D/2,)
    freq = pos.unsqueeze(-1) * omega  # (N, D/2)
    emb_sin = freq.sin()
    emb_cos = freq.cos()
    emb_sin = emb_sin.squeeze(-1).repeat(1, 1, 1, 2)
    emb_cos = emb_cos.squeeze(-1).repeat(1, 1, 1, 2)
    y = x.unflatten(-1, (-1, 2))
    y1, y2 = y.unbind(dim=-1)
    y = torch.stack((-y2, y1), dim=-1)
    y = y.flatten(-2)
    return (x * emb_cos) + (y * emb_sin)


class PatchEmbeddings3D(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        size = (cfg.tubelet_size, cfg.patch_size, cfg.patch_size)
        self.proj = nn.Conv3d(cfg.in_chans, cfg.hidden_size, kernel_size=size, stride=size)

    def forward(self, x):
        return self.proj(x).flatten(2).transpose(1, 2)


class Embeddings(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.tubelet_size = cfg.tubelet_size
        self.patch_embeddings = PatchEmbeddings3D(cfg)

    def forward(self, x):  # [B, T, C, H, W]
        num_frames = x.shape[1]
        x = x.permute(0, 2, 1, 3, 4)  # [B, C, T, H, W]
        if num_frames < self.tubelet_size:  # fewer frames than one tubelet: the frames are repeated
            x = x.repeat(1, 1, self.tubelet_size, 1, 1)
        x = x.to(dtype=self.patch_embeddings.proj.weight.dtype)
        return self.patch_embeddings(x)


class RopeAttention(nn.Module):
    """Self-attention with 3D rotary positions (frame, row, column) on the queries and keys."""

    def __init__(self, cfg):
        super().__init__()
        self.num_attention_heads = cfg.num_attention_heads
        self.attention_head_size = int(cfg.hidden_size / cfg.num_attention_heads)
        self.all_head_size = self.num_attention_heads * self.attention_head_size
        self.query = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.key = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.value = nn.Linear(cfg.hidden_size, self.all_head_size, bias=cfg.qkv_bias)
        self.proj = nn.Linear(cfg.hidden_size, cfg.hidden_size)
        self.grid_size = cfg.crop_size // cfg.patch_size
        self.grid_hw = None  # (rows, cols) of patches; None = the official square grid (crop_size / patch_size). set_grid() for H != W
        self.d_dim = self.h_dim = self.w_dim = int(2 * ((self.attention_head_size // 3) // 2))
        self.scaling = self.attention_head_size**-0.5

    def get_position_ids(self, x):
        ids = torch.arange(x.size(1), device=x.device)
        gh, gw = self.grid_hw or (self.grid_size, self.grid_size)
        tokens_per_frame = int(gh * gw)
        frame_ids = ids // tokens_per_frame
        height_ids = (ids - tokens_per_frame * frame_ids) // gw
        width_ids = (ids - tokens_per_frame * frame_ids) - gw * height_ids
        return frame_ids, height_ids, width_ids

    def apply_rotary_embeddings(self, qk, pos_ids):
        d_mask, h_mask, w_mask = pos_ids
        s = 0
        qkd = rotate_queries_or_keys(qk[..., s:s + self.d_dim], pos=d_mask)
        s += self.d_dim
        qkh = rotate_queries_or_keys(qk[..., s:s + self.h_dim], pos=h_mask)
        s += self.h_dim
        qkw = rotate_queries_or_keys(qk[..., s:s + self.w_dim], pos=w_mask)
        s += self.w_dim
        if s < self.attention_head_size:  # head dims left over after three equal parts stay unrotated
            return torch.cat([qkd, qkh, qkw, qk[..., s:]], dim=-1)
        return torch.cat([qkd, qkh, qkw], dim=-1)

    def forward(self, hidden_states):
        batch_size = hidden_states.shape[0]
        shape = (batch_size, -1, self.num_attention_heads, self.attention_head_size)
        query_layer = self.query(hidden_states).view(shape).transpose(1, 2)
        key_layer = self.key(hidden_states).view(shape).transpose(1, 2)
        value_layer = self.value(hidden_states).view(shape).transpose(1, 2)
        pos_ids = self.get_position_ids(hidden_states)
        key_layer = self.apply_rotary_embeddings(key_layer, pos_ids)
        query_layer = self.apply_rotary_embeddings(query_layer, pos_ids)
        context_layer = F.scaled_dot_product_attention(query_layer, key_layer, value_layer, attn_mask=None,
                                                       dropout_p=0.0, scale=self.scaling, is_causal=False)
        context_layer = context_layer.transpose(1, 2).contiguous()
        return self.proj(context_layer.reshape(context_layer.size()[:-2] + (self.all_head_size,)))


class MLP(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.fc1 = nn.Linear(cfg.hidden_size, int(cfg.hidden_size * cfg.mlp_ratio), bias=True)
        self.fc2 = nn.Linear(int(cfg.hidden_size * cfg.mlp_ratio), cfg.hidden_size, bias=True)

    def forward(self, hidden_state):
        return self.fc2(F.gelu(self.fc1(hidden_state)))


class Layer(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.norm1 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.attention = RopeAttention(cfg)
        self.norm2 = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)
        self.mlp = MLP(cfg)

    def forward(self, hidden_states):
        hidden_states = self.attention(self.norm1(hidden_states)) + hidden_states
        return self.mlp(self.norm2(hidden_states)) + hidden_states


class Encoder(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.embeddings = Embeddings(cfg)
        self.layer = nn.ModuleList([Layer(cfg) for _ in range(cfg.num_hidden_layers)])
        self.layernorm = nn.LayerNorm(cfg.hidden_size, eps=cfg.layer_norm_eps)

    def forward(self, pixel_values_videos):
        hidden_states = self.embeddings(pixel_values_videos)
        for layer in self.layer:
            hidden_states = layer(hidden_states)
        return self.layernorm(hidden_states)


class VJEPA2(nn.Module):
    """The encoder of VJEPA2Model. State-dict keys = the official ones (encoder.*)."""

    def __init__(self, cfg):
        super().__init__()
        self.config = cfg
        self.encoder = Encoder(cfg)

    @property
    def dtype(self):
        return self.encoder.embeddings.patch_embeddings.proj.weight.dtype

    def get_vision_features(self, pixel_values_videos):
        """normalized clips [B, T, 3, H, W] -> tokens [B, (T / tubelet) * (H / patch) * (W / patch), hidden]
        (encoder output after the final LayerNorm = last_hidden_state of the official model)."""
        return self.encoder(pixel_values_videos)


def set_grid(model, height, width):
    """RoPE positions for an input of height x width pixels: (height / patch) rows x (width / patch) columns per frame,
    as the facebookresearch/vjepa2 RoPEAttention does with H_patches / W_patches. None, None = back to the official
    transformers behaviour (square grid crop_size / patch_size), which the score code uses; a square input of crop_size
    gives the same positions either way."""
    if height is None:
        hw = None
    else:
        ps = model.config.patch_size
        if height % ps or width % ps:
            raise ValueError(f"input {height}x{width} is not a multiple of patch {ps}")
        hw = (height // ps, width // ps)
    for layer in model.encoder.layer:
        layer.attention.grid_hw = hw


def load_model(model_key):
    """HF-format checkpoint folder -> VJEPA2 on the CPU in float32, eval mode. Every encoder weight must be there."""
    from safetensors import safe_open

    model = VJEPA2(read_config(model_key))
    path = os.path.join(model_key, "model.safetensors")
    with safe_open(path, framework="pt", device="cpu") as f:
        state = {k[len("encoder."):]: f.get_tensor(k) for k in f.keys() if k.startswith("encoder.")}
    if not state:
        raise ValueError(f"{path} has no encoder.* weights")
    model.encoder.load_state_dict(state, strict=True)
    return model.eval()


class VideoPreprocess:
    """The steps of VJEPA2VideoProcessor on one clip: short side -> int(crop * 256 / 224) (bilinear with antialias, on
    the uint8 frames), center crop, then (x - 255 mean) / (255 std) in float32. The resize size always comes from the
    crop size, as in the official class."""

    def __init__(self, crop_size=256, image_mean=IMAGENET_MEAN, image_std=IMAGENET_STD):
        if isinstance(crop_size, dict):
            crop_size = (crop_size["height"], crop_size.get("width", crop_size["height"]))
        elif isinstance(crop_size, int):
            crop_size = (crop_size, crop_size)
        else:
            raise ValueError(f"crop_size {crop_size!r}: an integer or a dictionary with a 'height' key")
        self.crop_size = {"height": int(crop_size[0]), "width": int(crop_size[1])}
        self.size = {"shortest_edge": int(self.crop_size["height"] * 256 / 224)}
        self.image_mean = [float(v) for v in image_mean]
        self.image_std = [float(v) for v in image_std]
        self.rescale_factor = 1 / 255

    @classmethod
    def from_dir(cls, model_key):
        """<model_key>/video_preprocessor_config.json when it is there, else the defaults for the model's crop size.
        A config that asks for a step other than the ones written here is refused."""
        path = os.path.join(model_key, "video_preprocessor_config.json")
        if not os.path.isfile(path):
            return cls(crop_size=read_config(model_key).crop_size)
        with open(path) as f:
            c = json.load(f)
        bad = [k for k in ("do_resize", "do_center_crop", "do_rescale", "do_normalize") if c.get(k) is False]
        bad += [k for k in ("do_convert_rgb", "do_sample_frames", "do_pad") if c.get(k)]
        if c.get("resample") not in (None, 2):  # 2 = PIL bilinear
            bad.append("resample")
        if c.get("rescale_factor") is not None and abs(c["rescale_factor"] - 1 / 255) > 1e-12:
            bad.append("rescale_factor")
        if bad:
            raise ValueError(f"{path}: not supported here: " + ", ".join(f"{k}={c.get(k)!r}" for k in bad))
        return cls(crop_size=c.get("crop_size", 256), image_mean=c.get("image_mean") or IMAGENET_MEAN,
                   image_std=c.get("image_std") or IMAGENET_STD)

    def __call__(self, frames):
        """frames: uint8 [T, 3, h, w] on the CPU -> normalized float32 [T, 3, crop height, crop width]."""
        if frames.dtype != torch.uint8 or frames.ndim != 4 or frames.shape[1] != 3 or frames.device.type != "cpu":
            raise ValueError(f"frames must be uint8 [T, 3, h, w] on the CPU, got {frames.dtype} {tuple(frames.shape)} "
                             f"{frames.device}")
        height, width = frames.shape[-2:]
        short, long = (width, height) if width <= height else (height, width)
        new_short = self.size["shortest_edge"]
        new_long = int(new_short * long / short)
        new_size = (new_long, new_short) if width <= height else (new_short, new_long)
        x = frames
        if new_size != (height, width):  # torchvision's resize on uint8 without its choice between uint8 and float
            x = F.interpolate(frames, size=list(new_size), mode="bilinear", align_corners=False, antialias=True)
        crop_height, crop_width = self.crop_size["height"], self.crop_size["width"]
        image_height, image_width = x.shape[-2:]
        if crop_height > image_height or crop_width > image_width:  # only a crop wider than 256/224 of its height:
            raise ValueError(f"crop {crop_height}x{crop_width} is larger than the resized frame "  # the official code pads
                             f"{image_height}x{image_width}")
        crop_top = int((image_height - crop_height) / 2.0)
        crop_left = int((image_width - crop_width) / 2.0)
        x = x[..., crop_top:crop_top + crop_height, crop_left:crop_left + crop_width]
        mean = torch.tensor(self.image_mean) * (1.0 / self.rescale_factor)  # rescale and normalize in one step
        std = torch.tensor(self.image_std) * (1.0 / self.rescale_factor)
        return x.to(dtype=torch.float32).sub(mean.view(-1, 1, 1)).div_(std.view(-1, 1, 1))

    def to_uint8(self, x):
        """normalized [..., 3, H, W] -> the uint8 frames the model saw."""
        mean = torch.tensor(self.image_mean, dtype=x.dtype).view(3, 1, 1)
        std = torch.tensor(self.image_std, dtype=x.dtype).view(3, 1, 1)
        return ((x * std + mean).clamp(0, 1) * 255.0).round().to(torch.uint8)


def made_up_clip(T, height, width):
    """A made-up uint8 clip [T, 3, height, width] from integer arithmetic (the same on every machine and version)."""
    t, c, y, x = torch.meshgrid(torch.arange(T), torch.arange(3), torch.arange(height), torch.arange(width), indexing="ij")
    return ((3 * x + 5 * y + 17 * t + 80 * c + 2 * ((x * y) % 97)) % 256).to(torch.uint8)


@contextlib.contextmanager
def torchvision_uint8_resize():
    """Inside, torchvision resizes uint8 frames as uint8 on any CPU (see the top of this file). Gives False when the
    installed torchvision has no such switch."""
    try:
        from torchvision.transforms.v2.functional import _geometry as g
        old = g._do_native_uint8_resize_on_cpu
    except (ImportError, AttributeError):
        yield False
        return
    g._do_native_uint8_resize_on_cpu = lambda interpolation: True
    try:
        yield True
    finally:
        g._do_native_uint8_resize_on_cpu = old


def write_json(path, obj):
    if path:
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        with open(path + ".tmp", "w") as f:
            json.dump(obj, f, indent=1)
        os.replace(path + ".tmp", path)


def main(argv=None):
    ap = argparse.ArgumentParser(description="V-JEPA 2 in plain torch: output for one clip, compared with the "
                                             "official transformers classes when they are installed, and with a "
                                             "reference written on another machine or environment.")
    ap.add_argument("--model_key", required=True, help="checkpoint dir (HF format)")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--T", type=int, default=4)
    ap.add_argument("--height", type=int, default=360)
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--video", default="", help="a video file instead of the made-up clip: T frames as measure.py reads "
                                                "them (4 fps, center), so that --ref also compares the decoding")
    ap.add_argument("--ref_out", default="", help="write the model input and the mean token embedding here (.npz)")
    ap.add_argument("--ref", default="", help="an .npz written by --ref_out: compare this environment with it")
    ap.add_argument("--ref_tol", type=float, default=1e-3,
                    help="largest allowed |difference| of the embedding against --ref (the model input must be equal)")
    ap.add_argument("--json_out", default="", help="write what is printed here as numbers (.json)")
    a = ap.parse_args(argv)
    if a.ref and a.ref_out and os.path.realpath(a.ref) == os.path.realpath(a.ref_out):
        print("[vjepa2_torch] FAIL: --ref and --ref_out are the same file (the reference would be overwritten before the "
              "comparison)")
        return 2
    import numpy as np

    device = torch.device(a.device)
    model = load_model(a.model_key).to(device)
    pre = VideoPreprocess.from_dir(a.model_key)
    cfg = model.config
    if a.video:
        from . import videos
        frames, meta = videos.read_clip(a.video, a.T)
        clip = f"{os.path.basename(a.video)} frames {meta['frames']}"
    else:
        frames = made_up_clip(a.T, a.height, a.width)
        clip = "made-up"
    frames_sha = hashlib.sha256(frames.numpy().tobytes()).hexdigest()
    x = pre(frames)
    with torch.no_grad():
        tokens = model.get_vision_features(x[None].to(device)).float().cpu()
    emb = tokens.mean(dim=1)[0]
    print(f"[vjepa2_torch] {a.model_key}: layers {cfg.num_hidden_layers} hidden {cfg.hidden_size} heads "
          f"{cfg.num_attention_heads} crop {cfg.crop_size} patch {cfg.patch_size} tubelet {cfg.tubelet_size} | "
          f"python {sys.version.split()[0]} torch {torch.__version__} cpu {torch.backends.cpu.get_cpu_capability()} "
          f"device {device}")
    print(f"[vjepa2_torch] clip {clip} {tuple(frames.shape)} sha256 {frames_sha[:16]} -> input {tuple(x.shape)} sha256 "
          f"{hashlib.sha256(x.numpy().tobytes()).hexdigest()[:16]} -> tokens {tuple(tokens.shape)} | embedding norm "
          f"{emb.norm().item():.6f} first {[round(v, 6) for v in emb[:4].tolist()]} sha256 "
          f"{hashlib.sha256(emb.numpy().tobytes()).hexdigest()[:16]}")
    ok = bool(torch.isfinite(tokens).all())
    if not ok:
        print("[vjepa2_torch] FAIL: the output has non-finite values")
    res = {"model_key": a.model_key, "clip": clip, "shape": list(frames.shape), "frames_sha256": frames_sha,
           "input_sha256": hashlib.sha256(x.numpy().tobytes()).hexdigest(), "embedding_norm": emb.norm().item(),
           "finite": ok, "device": str(device), "python": sys.version.split()[0], "torch": torch.__version__,
           "cpu": torch.backends.cpu.get_cpu_capability(), "official": None, "reference": None}

    try:
        import transformers
        from transformers import VJEPA2Model, VJEPA2VideoProcessor
    except ImportError:
        print("[vjepa2_torch] official classes: not in this environment (transformers >= 4.53 has them), not compared")
    else:
        if os.path.isfile(os.path.join(a.model_key, "video_preprocessor_config.json")):
            hf_pre = VJEPA2VideoProcessor.from_pretrained(a.model_key, local_files_only=True)
        else:
            hf_pre = VJEPA2VideoProcessor(crop_size=cfg.crop_size)
        hf = VJEPA2Model.from_pretrained(a.model_key, attn_implementation="sdpa", local_files_only=True).to(device).eval()
        with torch.no_grad():
            tokens_hf = hf.get_vision_features(x[None].to(device)).float().cpu()
        d_tok = (tokens - tokens_hf).abs().max().item()
        x_here = hf_pre(frames, return_tensors="pt")["pixel_values_videos"][0].float()
        lv = (pre.to_uint8(x).int() - pre.to_uint8(x_here).int()).abs()
        with torchvision_uint8_resize() as forced:
            x_u8 = hf_pre(frames, return_tensors="pt")["pixel_values_videos"][0].float()
        d_x = (x - x_u8).abs().max().item() if forced else None
        same = d_tok == 0.0 and (d_x == 0.0 if forced else int(lv.max()) <= 1)
        ok = ok and same
        res["official"] = {"transformers": transformers.__version__, "tokens_max_abs_diff": d_tok,
                           "input_max_abs_diff_uint8_resize": d_x, "input_levels_differ_share": (lv > 0).float().mean().item(),
                           "input_levels_differ_max": int(lv.max()), "same": same}
        print(f"[vjepa2_torch] official classes (transformers {transformers.__version__}): tokens for the same input "
              f"max|diff| {d_tok:.3g}; model input with torchvision resizing on uint8 max|diff| "
              f"{'%.3g' % d_x if forced else 'not available'}; model input as torchvision resizes on this CPU: "
              f"{100 * (lv > 0).float().mean().item():.2f} % of the values differ, by at most {int(lv.max())} level(s) "
              f"-> {'SAME' if same else 'DIFFERENT'}")

    if a.ref_out:
        os.makedirs(os.path.dirname(os.path.abspath(a.ref_out)), exist_ok=True)
        np.savez_compressed(a.ref_out, x=x.numpy(), emb=emb.numpy(), clip=clip, shape=list(frames.shape),
                            frames_sha=frames_sha, torch=torch.__version__, python=sys.version.split()[0],
                            cpu=torch.backends.cpu.get_cpu_capability())
        print(f"[vjepa2_torch] reference written: {a.ref_out}")
    if a.ref:
        r = np.load(a.ref)
        if str(r["clip"]) != clip or r["shape"].tolist() != list(frames.shape):
            print(f"[vjepa2_torch] FAIL: --ref was made for another clip: {r['clip']} {tuple(r['shape'].tolist())}")
            write_json(a.json_out, {**res, "reference": {"ref": a.ref, "error": "made for another clip", "clip": str(r["clip"])},
                                    "ok": False})
            return 1
        d_x = (x - torch.from_numpy(r["x"])).abs().max().item()
        d_emb = (emb - torch.from_numpy(r["emb"])).abs().max().item()
        frames_equal = str(r["frames_sha"]) == frames_sha  # decoded frames differ = another decoding: not the same clip
        near = frames_equal and d_x == 0.0 and d_emb <= a.ref_tol
        ok = ok and near
        res["reference"] = {"ref": a.ref, "python": str(r["python"]), "torch": str(r["torch"]), "cpu": str(r["cpu"]),
                            "frames_equal": frames_equal, "input_max_abs_diff": d_x,
                            "embedding_max_abs_diff": d_emb, "tolerance": a.ref_tol, "within": near}
        print(f"[vjepa2_torch] reference (python {r['python']}, torch {r['torch']}, cpu {r['cpu']}): frames "
              f"{'equal' if frames_equal else 'DIFFERENT (must be equal)'}, model input max|diff| {d_x:.3g} "
              f"(must be 0), embedding max|diff| {d_emb:.3g} (tolerance {a.ref_tol:g}) -> "
              f"{'WITHIN' if near else 'OUTSIDE'}")
    print(f"[vjepa2_torch] {'OK' if ok else 'FAIL'}")
    write_json(a.json_out, {**res, "ok": ok})
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
