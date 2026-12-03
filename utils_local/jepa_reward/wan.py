"""Wan2.2-TI2V-5B (diffusers) 공통: pipeline·transformer 불러오기, LoRA, flow-matching 학습 항, mp4 쓰기.

LoRA: 고정 Linear 옆에 fp32 down/up (up=0 으로 시작 → 처음엔 원 모델과 같음). 대상은 attention q/k/v/out 과 time embedding linear
  (vd_pgml utils_local/motion_loss/lora.py 의 "wan" pattern 과 같은 정규식을 여기 새로 둠; vd_pgml code 는 import 하지 않음).
flow matching (diffusers FlowMatch 규약, Wan): σ = shift·u/(1+(shift−1)u), x_s = (1−σ)x0 + σε, target v = ε − x0, timestep = 1000σ.
  Wan2.2 TI2V 는 expand_timesteps: timestep 이 (B, seq) = latent token 마다 같은 값 (t2v 에서는 mask 가 모두 1).
"""
import json
import os
import re

import numpy as np
import torch
import torch.nn as nn

TARGET = re.compile(r"(attn[12]\.(to_q|to_k|to_v|to_out\.0)|condition_embedder\.(time_embedder\.linear_[12]|time_proj))$")
NEG = ("色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，"
       "多余的手指，画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走")


class LoRALinear(nn.Module):
    def __init__(self, base, rank=16, alpha=None):
        super().__init__()
        self.base = base
        for p in self.base.parameters():
            p.requires_grad_(False)
        self.rank = min(rank, base.in_features, base.out_features)
        self.scale = (alpha if alpha is not None else rank) / self.rank
        self.down = nn.Linear(base.in_features, self.rank, bias=False, device=base.weight.device, dtype=torch.float32)
        self.up = nn.Linear(self.rank, base.out_features, bias=False, device=base.weight.device, dtype=torch.float32)
        nn.init.normal_(self.down.weight, std=1.0 / self.rank)
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        out = self.base(x)
        low = x.dtype == torch.bfloat16                     # 가중치는 fp32 로 두고 계산만 bf16 (활성값 메모리 절반); cache 를 끄면 no_grad 구간의 cast 가 남지 않음
        with torch.autocast(device_type=x.device.type, dtype=torch.bfloat16, enabled=low, cache_enabled=False):
            d = self.up(self.down(x if low else x.to(self.down.weight.dtype))) * self.scale
        return out + d.to(out.dtype)


def inject(model, rank=16, alpha=None, pattern=TARGET):
    for p in model.parameters():
        p.requires_grad_(False)
    names = []
    for name, mod in list(model.named_modules()):
        if isinstance(mod, nn.Linear) and pattern.search(name):
            parent = model.get_submodule(name.rsplit(".", 1)[0]) if "." in name else model
            key = name.rsplit(".", 1)[-1]
            new = LoRALinear(mod, rank, alpha)
            if isinstance(parent, nn.ModuleList):
                parent[int(key)] = new
            else:
                setattr(parent, key, new)
            names.append(name)
    if not names:
        raise RuntimeError("LoRA 대상 Linear 가 없음")
    return names


def lora_state(model):
    return {k: v.detach().cpu() for k, v in model.state_dict().items() if ".down." in k or ".up." in k}


def save_lora(model, path, **meta):
    from safetensors.torch import save_file
    tmp = path + ".tmp"
    save_file(lora_state(model), tmp)
    os.replace(tmp, path)
    with open(path + ".json.tmp", "w") as f:                # 완료 표시 json 도 tmp → rename (끊겨도 반쯤 쓴 json 이 남지 않게)
        json.dump(meta, f, indent=1)
    os.replace(path + ".json.tmp", path + ".json")


def load_lora(model, path, rank=16, alpha=None):
    from safetensors.torch import load_file
    names = inject(model, rank, alpha)
    sd = load_file(path)
    missing = [k for k in lora_state(model) if k not in sd]
    if missing:
        raise RuntimeError(f"LoRA 파일에 없는 key {len(missing)} 개 (rank·대상이 다름?): {missing[:3]}")
    model.load_state_dict(sd, strict=False)
    return names


def flow_shift(ckpt, default=5.0):
    try:
        return float(json.load(open(os.path.join(ckpt, "scheduler", "scheduler_config.json"))).get("flow_shift", default))
    except OSError:
        return default


def flow_sigma(u, shift):
    return shift * u / (1 + (shift - 1) * u)


def expand_timestep(t, latents, patch=(1, 2, 2)):
    """t: (B,) → (B, seq) (Wan2.2 expand_timesteps; seq = F·(H/2)·(W/2))."""
    B, _, F, H, W = latents.shape
    seq = (F // patch[0]) * (H // patch[1]) * (W // patch[2])
    return t[:, None].expand(B, seq)


def load_pipeline(ckpt, lora_path=None, rank=16, cpu_offload=True, device="cuda"):
    """WanPipeline: VAE fp32, 나머지 bf16 (vd_pgml backbones 의 wan22_ti2v_5b 와 같은 정밀도). 오프라인 (local_files_only)."""
    import diffusers
    vae = diffusers.AutoencoderKLWan.from_pretrained(ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True)
    pipe = diffusers.WanPipeline.from_pretrained(ckpt, vae=vae, torch_dtype=torch.bfloat16, local_files_only=True)
    if lora_path:
        load_lora(pipe.transformer, lora_path, rank)
    pipe.enable_model_cpu_offload(device=device) if cpu_offload else pipe.to(device)
    return pipe


def file_fp(path, chunk=1 << 20):
    """파일 지문 (내용 일부): 크기 + 앞·뒤 chunk 의 sha256 (가중치 수 GB 를 다 읽지 않음). 없으면 None."""
    import hashlib
    if not os.path.isfile(path):
        return None
    n = os.path.getsize(path); h = hashlib.sha256(str(n).encode())
    with open(path, "rb") as f:
        h.update(f.read(chunk))
        if n > chunk:
            f.seek(max(chunk, n - chunk)); h.update(f.read(chunk))
    return h.hexdigest()[:16]


def ckpt_fp(ckpt, subs=None):
    """ckpt 폴더 (또는 그 안 subs 폴더들) 의 가중치·설정 파일 지문: 상대 경로 + file_fp + HF etag (.cache/huggingface/download/<f>.metadata
    둘째 줄 = LFS sha256, 있으면). 경로·mtime 은 넣지 않음 (같은 가중치의 복사본은 같음). basename 만 비교하던 resume 조건을 대신함."""
    import hashlib
    items = []
    tops = [os.path.join(ckpt, s) for s in subs] if subs else [ckpt]
    for top in tops:
        for dp, dn, fn in os.walk(top):
            dn[:] = sorted(d for d in dn if not d.startswith("."))
            for f in sorted(fn):
                if f.startswith(".") or f.endswith((".md", ".ipynb", ".png", ".jpg", ".lock")):
                    continue
                q = os.path.join(dp, f); rel = os.path.relpath(q, ckpt)
                meta = os.path.join(ckpt, ".cache", "huggingface", "download", rel + ".metadata")
                etag = None
                if os.path.isfile(meta):
                    lines = open(meta).read().split("\n")
                    etag = lines[1].strip() if len(lines) > 1 else None
                items.append([rel, file_fp(q), etag])
    if not items:
        return "missing"
    return hashlib.sha256(json.dumps(items).encode()).hexdigest()[:16]


def load_transformer(ckpt, device="cuda"):
    import diffusers
    return diffusers.WanTransformer3DModel.from_pretrained(ckpt, subfolder="transformer", torch_dtype=torch.bfloat16,
                                                           local_files_only=True).to(device)


def write_mp4(path, frames, fps):
    """frames: float [T, H, W, 3] in [0, 1] (pipeline output_type np) → mp4 (libx264 yuv420p, crf 18). tmp → os.replace."""
    import av
    arr = (np.clip(frames, 0, 1) * 255).round().astype(np.uint8)
    tmp = path + ".tmp.mp4"
    with av.open(tmp, "w") as c:
        s = c.add_stream("libx264", rate=int(fps))
        s.width, s.height, s.pix_fmt = arr.shape[2], arr.shape[1], "yuv420p"
        s.options = {"crf": "18"}
        for fr in arr:
            for p in s.encode(av.VideoFrame.from_ndarray(fr, format="rgb24")):
                c.mux(p)
        for p in s.encode():
            c.mux(p)
    os.replace(tmp, path)
