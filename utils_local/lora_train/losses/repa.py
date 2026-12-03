"""VideoREPA (NeurIPS 2025) TRD loss — Wan2.2-TI2V-5B 판. baseline arm (B9 의 `videorepa`).

출처 (고치지 않고 계산만 옮김): utils_local/third_party/VideoREPA @ 8d581dc (github aHapBean/VideoREPA, Apache-2.0)
  - TRD loss: finetune/models/cogvideox_t2v_align/lora_trainer.py  compute_loss() 의 `token_relation_distillation` 갈래
      align_sim = <norm(student_i), norm(student_j)>, target_sim = <norm(teacher_i), norm(teacher_j)> (모든 frame·token 쌍),
      L_TRD = mean(relu(|align_sim − target_sim| − margin)),  L = L_diffusion + proj_coeff · L_TRD  (finetune/trainer.py)
  - student projector: finetune/models/cogvideox_t2v_align/models/cogvideox_align.py  build_mlp (Linear→SiLU→Linear→SiLU→Linear,
      hidden 2048) + downsampler_cogvideo_output (Conv2d k=s=3) — 둘 다 학습 (LoRA 와 함께), 생성 때는 안 씀.
  - teacher: finetune/models/cogvideox_t2v_align/models/ssl/VideoMAEv2.py  vit_base_patch16_224 (use_mean_pooling → 마지막 block 출력,
      norm 없음), 고정 sin-cos 위치 embedding 을 bicubic (공간)·trilinear (시간) 로 보간 (interpolate_pos_embed), 입력 = 첫 frame 뺀
      frame 을 bicubic 으로 줄이고 ImageNet mean/std 정규화 (compute_loss 의 전처리). 기본 값 (scripts/multigpu_VideoREPA_5B_lora.sh):
      align_models VideoMAEv2, align_layer 18 (CogVideoX-5B 42 block 중), align_dims 768, proj_coeff 0.5, margin 0.1.

Wan2.2-TI2V-5B 에 맞춘 것 (B9):
  - align block: --repa_layer 기본 13 (30 block 중; VideoREPA 의 18/42 ≈ 0.43 깊이를 비례로 옮김 → 12.9 → 13). hook 은 blocks[layer−1] 출력.
  - token 격자: Wan VAE 4×16×16 + patch (1,2,2) → latent token (F_lat, H/32, W/32). CogVideoX (VAE 4×8×8 + patch 2 → H/16) 와 달라
      공간 downsample 배수 --repa_ds (기본 1; teacher 입력 = (H/32/ds·16, W/32/ds·16) = H/(2ds)) 를 둠. 256×448 → token 8×14 →
      teacher 입력 128×224 (ViT-B/16 → 8×14). VideoREPA 는 480×720 → token 30×45 → ds 3 → 10×15, teacher 입력 160×240 (H/3).
  - 시간: VideoREPA 와 같게 첫 latent frame (첫 video frame 하나만 담음) 을 빼고 student 를 ×2 trilinear 로 늘림 ↔ teacher 는 첫 frame 뺀
      4k frame 을 tubelet 2 로 2k token. Wan 17 frame → latent 5 → 4 → 8 = teacher 16 frame / 2. (97 frame → 24 → 48 = 96 / 2.)
  - teacher 위치 embedding: (8, 14, 14) 표를 (2k, h', w') 로 보간 (VideoREPA 는 시간 ×3 고정 = 48 frame 용; 여기선 목표 크기로).
  - V-JEPA 2 teacher (--repa_teacher vjepa2): utils_local.jepa_score.vjepa2_torch, dim 1024, 마지막 LayerNorm 을 뺌 (VideoREPA 의
      VJEPA2 갈래가 norm 을 Identity 로 바꾸는 것과 같음), 입력 [B, T, 3, H, W] 같은 정규화. 직사각 입력 (예 128×224) 이라
      RoPE 위치는 실제 patch 격자 (H/16 행 × W/16 열; vjepa2_torch.set_grid) 로 매김 = 공식 facebookresearch/vjepa2 RoPEAttention 의
      H_patches·W_patches (VideoREPA 가 torch.hub 로 부르는 것). 점수 code (JEPA-SCORE) 의 정사각 기본 동작은 그대로.
teacher feature 는 고정 frame·고정 model 이라 clip 마다 한 번만 계산해 둔다 (cache_teacher; 학습 중 teacher 를 GPU 에 두지 않음).
CogVideoX-5B (train.py --backbone cogvideox, 2026-11-17 B16) = 공식 그대로: block 출력 tuple 의 hidden_states (video token) 를 받고,
  --repa_layer 기본 18, --repa_ds 기본 3, token 격자 (F, H/16, W/16) (teacher_size px=16 → teacher 입력 H/3 = M:190 의 H // 3),
  teacher frame 은 공식 dataset frame 규칙 (cogvideox.read_clip) 으로 읽음 (cache 지문의 prep 이 달라 Wan cache 와 섞이지 않음).
  backend 별 부분 (block 목록·token 격자) 은 ctx["bk"] (lora_train/backbone.py) 에서; ctx 에 bk 가 없으면 옛 Wan 동작."""
import json
import math
import os
from functools import partial

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from utils_local.lora_train.losses.base import Loss

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


# ---------------------------------------------------------------- TRD (lora_trainer.py 의 식)
def trd_loss(s, t, margin=0.1):
    """s: student [B, N, C], t: teacher [B, N, D] (N = 같은 순서의 frame·token). → 스칼라.
    = mean_{b,i,j} relu(|<ŝ_i, ŝ_j> − <t̂_i, t̂_j>| − margin)  (VideoREPA 의 bmm·expand 판과 같은 값; 주석의 '간결한 판')."""
    s = F.normalize(s.float(), dim=-1); t = F.normalize(t.float(), dim=-1)
    return F.relu((s @ s.transpose(1, 2) - t @ t.transpose(1, 2)).abs() - margin).mean()


def build_mlp(hidden_size, projector_dim, align_dim):
    return nn.Sequential(nn.Linear(hidden_size, projector_dim), nn.SiLU(), nn.Linear(projector_dim, projector_dim), nn.SiLU(),
                         nn.Linear(projector_dim, align_dim))


class RepaHead(nn.Module):
    """student 쪽: Wan block 출력 [B, F·h·w, 3072] → projector → 첫 latent frame 빼기 → 시간 ×2 trilinear → frame 마다 Conv2d(k=s=ds)
    → [B, 2(F−1)·(h/ds)·(w/ds), align_dim]."""

    def __init__(self, hidden=3072, align_dim=768, projector_dim=2048, ds=1):
        super().__init__()
        self.proj = build_mlp(hidden, projector_dim, align_dim)
        self.down = nn.Conv2d(align_dim, align_dim, kernel_size=ds, stride=ds)
        self.ds = ds

    def forward(self, h, grid):
        Fl, hh, ww = grid
        B = h.shape[0]
        x = self.proj(h.float()).reshape(B, Fl, hh, ww, -1)[:, 1:]                      # B, F−1, h, w, C
        x = x.permute(0, 4, 1, 2, 3)
        x = F.interpolate(x, scale_factor=(2.0, 1.0, 1.0), mode="trilinear")           # B, C, 2(F−1), h, w
        C, Ft = x.shape[1], x.shape[2]
        x = self.down(x.permute(0, 2, 1, 3, 4).reshape(B * Ft, C, hh, ww))              # BF, C, h/ds, w/ds
        return x.reshape(B, Ft, C, -1).permute(0, 1, 3, 2).reshape(B, -1, C)


# ---------------------------------------------------------------- teacher: VideoMAEv2 ViT-B/16 (VideoMAEv2.py 의 필요한 부분만)
class _Attn(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        self.h = heads; self.scale = (dim // heads) ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=False)
        self.q_bias = nn.Parameter(torch.zeros(dim)); self.v_bias = nn.Parameter(torch.zeros(dim))
        self.proj = nn.Linear(dim, dim)

    def forward(self, x):
        B, N, C = x.shape
        bias = torch.cat((self.q_bias, torch.zeros_like(self.v_bias), self.v_bias))
        q, k, v = F.linear(x, self.qkv.weight, bias).reshape(B, N, 3, self.h, -1).permute(2, 0, 3, 1, 4)
        a = ((q * self.scale) @ k.transpose(-2, -1)).softmax(-1)
        return self.proj((a @ v).transpose(1, 2).reshape(B, N, -1))


class _Block(nn.Module):
    def __init__(self, dim, heads):
        super().__init__()
        ln = partial(nn.LayerNorm, eps=1e-6)
        self.norm1, self.attn, self.norm2 = ln(dim), _Attn(dim, heads), ln(dim)
        self.mlp = nn.Sequential()
        self.mlp.fc1 = nn.Linear(dim, dim * 4); self.mlp.act = nn.GELU(); self.mlp.fc2 = nn.Linear(dim * 4, dim)

    def forward(self, x):
        x = x + self.attn(self.norm1(x))
        return x + self.mlp(self.norm2(x))


def sinusoid_table(n, d):
    pos = np.arange(n)[:, None] / np.power(10000, 2 * (np.arange(d) // 2) / d)[None]
    pos[:, 0::2] = np.sin(pos[:, 0::2]); pos[:, 1::2] = np.cos(pos[:, 1::2])
    return torch.tensor(pos, dtype=torch.float32)


class VideoMAEv2B(nn.Module):
    """vit_base_patch16_224 (all_frames 16, tubelet 2, embed 768, depth 12, heads 12, qkv_bias, LayerNorm eps 1e-6), 출력 = 마지막 block."""

    def __init__(self, dim=768, depth=12, heads=12, frames=16, img=224, patch=16, tubelet=2):
        super().__init__()
        self.patch, self.tubelet, self.dim = patch, tubelet, dim
        self.base_grid = (frames // tubelet, img // patch, img // patch)
        self.patch_embed = nn.Module()
        self.patch_embed.proj = nn.Conv3d(3, dim, kernel_size=(tubelet, patch, patch), stride=(tubelet, patch, patch))
        self.blocks = nn.ModuleList([_Block(dim, heads) for _ in range(depth)])

    def pos_embed(self, grid):
        """interpolate_pos_embed 와 같은 순서: (t, 14, 14) 표 → 공간 bicubic → 시간 trilinear → (t', h', w')."""
        t, h, w = self.base_grid
        pe = sinusoid_table(t * h * w, self.dim).reshape(t, h, w, self.dim).permute(0, 3, 1, 2)      # t, C, h, w
        pe = F.interpolate(pe, size=grid[1:], mode="bicubic", align_corners=False)
        pe = pe.permute(1, 0, 2, 3)[None]                                                             # 1, C, t, h', w'
        pe = F.interpolate(pe, size=grid, mode="trilinear", align_corners=False)
        return pe.permute(0, 2, 3, 4, 1).reshape(1, -1, self.dim)

    def forward(self, x):                      # x: [B, 3, T, H, W] 정규화된 frame
        B, _, T, H, W = x.shape
        grid = (T // self.tubelet, H // self.patch, W // self.patch)
        z = self.patch_embed.proj(x).flatten(2).transpose(1, 2)
        z = z + self.pos_embed(grid).to(z)
        for b in self.blocks:
            z = b(z)
        return z


def load_videomaev2(path):
    m = VideoMAEv2B()
    sd = torch.load(path, map_location="cpu", weights_only=False)
    sd = sd.get("module", sd.get("model", sd))
    sd = {(k[7:] if k.startswith("module.") else k[8:] if k.startswith("encoder.") else k): v for k, v in sd.items()}
    missing, unexpected = m.load_state_dict(sd, strict=False)
    if missing:
        raise RuntimeError(f"VideoMAEv2 가중치에 없는 key: {missing[:5]}")
    bad = [k for k in unexpected if not k.startswith(("fc_norm", "head"))]
    if bad:
        raise RuntimeError(f"VideoMAEv2 가중치에 모르는 key: {bad[:5]}")
    return m.eval()


def teacher_frames(frames255, H_t, W_t):
    """frames255: [T, 3, H, W] (0–255; aux_data.read_clip) → 첫 frame 빼고 bicubic (H_t, W_t), ImageNet 정규화 → [3, T−1, H_t, W_t]."""
    x = frames255[1:].float() / 255.0
    x = F.interpolate(x, size=(H_t, W_t), mode="bicubic", align_corners=False)
    m = torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1); s = torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    return ((x - m) / s).permute(1, 0, 2, 3).contiguous()


class Teacher:
    """name ∈ {VideoMAEv2, vjepa2} → __call__(x [B, 3, T, H, W]) = token [B, (T/2)·(H/16)·(W/16), D] (frame→행→열 순서)."""

    def __init__(self, name, path, device):
        self.name = name
        if name == "VideoMAEv2":
            self.m, self.dim = load_videomaev2(path).to(device), 768
        elif name == "vjepa2":
            from utils_local.jepa_score import vjepa2_torch as V
            self.m = V.load_model(path).to(device)
            self.m.encoder.layernorm = nn.Identity()          # VideoREPA VJEPA2 갈래: norm → Identity
            self.dim = self.m.config.hidden_size
        else:
            raise ValueError(f"teacher {name}")
        for p in self.m.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def __call__(self, x):
        if self.name == "VideoMAEv2":
            return self.m(x)
        from utils_local.jepa_score import vjepa2_torch as V
        V.set_grid(self.m, x.shape[3], x.shape[4])           # RoPE 행·열 = 실제 patch 격자 (H/16, W/16); 공식 vjepa2 repo 의 H_patches·W_patches
        try:
            return self.m.get_vision_features(x.permute(0, 2, 1, 3, 4))
        finally:
            V.set_grid(self.m, None, None)


def teacher_size(H, W, ds, px=32):
    """영상 H×W → token (H/px, W/px) (Wan px 32, CogVideoX px 16) → /ds → teacher 입력 (·16)."""
    hh, ww = H // px, W // px
    if hh % ds or ww % ds:
        raise ValueError(f"token 격자 {hh}×{ww} 가 --repa_ds {ds} 로 나눠지지 않음")
    return hh // ds * 16, ww // ds * 16


# ---------------------------------------------------------------- 학습 loss (registry)
class RepaLoss(Loss):
    """L = L_base + proj_coeff · L_TRD (VideoREPA 기본: coefficient 고정 0.5, margin 0.1)."""
    name = "repa"
    aux_name = "trd"

    def __init__(self, a):
        super().__init__(a)
        cog = getattr(a, "backbone", "wan") == "cogvideox"
        self.layer = a.repa_layer if a.repa_layer is not None else (18 if cog else 13)      # VideoREPA align_layer 18 / Wan 비례 13
        self.ds = a.repa_ds if a.repa_ds is not None else (3 if cog else 2 if getattr(a, "backbone", "wan") == "wan21" else 1)   # VideoREPA k=s=3 / Wan 1 / Wan2.1 2 (token 이 2 배 촘촘해 teacher 입력을 5B 와 같게)
        self.margin = a.repa_margin
        self.lambda_mode = a.lambda_mode or "fixed"
        self.lambda0 = a.lambda0 if a.lambda0 is not None else 0.5
        self.head = None; self.feats = {}; self._grab = False

    def conf(self):
        return {"lambda_mode": self.lambda_mode, "lambda0": self.lambda0, "repa_layer": self.layer, "repa_ds": self.ds,
                "repa_margin": self.margin, "repa_teacher": self.a.repa_teacher, "repa_projector_dim": self.a.repa_projector_dim}

    def setup(self, ctx):
        tr = ctx["tr"]
        blocks = ctx["bk"].blocks(tr) if ctx.get("bk") is not None else tr.blocks
        if not 1 <= self.layer <= len(blocks):
            raise ValueError(f"--repa_layer {self.layer} (1..{len(blocks)})")
        torch.manual_seed(self.a.seed * 7919 + 17)           # LoRA 초기값 (모든 arm 공통) 을 건드리지 않게 따로
        dim = ctx["teacher_dim"]
        self.head = RepaHead(tr.config.num_attention_heads * tr.config.attention_head_dim, dim, self.a.repa_projector_dim, self.ds).to(ctx["dev"])

        def hook(_m, _inp, out):
            if self._grab and "h" not in self.feats:
                self.feats["h"] = out[0] if isinstance(out, tuple) else out          # CogVideoX block = (hidden_states, encoder_hidden_states)
        blocks[self.layer - 1].register_forward_hook(hook)

    def extra_params(self):
        return list(self.head.parameters())

    def extra_state(self):
        return {k: v.detach().cpu() for k, v in self.head.state_dict().items()}

    def load_extra_state(self, sd):
        self.head.load_state_dict(sd)

    def before_grad_forward(self, ctx, b):
        self.feats.clear(); self._grab = True

    def aux(self, ctx, b, v):
        self._grab = False
        h = self.feats.pop("h")
        Fl, hh, ww = (ctx["bk"].token_grid(b["xt"]) if ctx.get("bk") is not None
                      else (b["xt"].shape[2], b["xt"].shape[3] // 2, b["xt"].shape[4] // 2))
        s = self.head(h, (Fl, hh, ww))
        t = torch.stack([ctx["teacher_feats"][ctx["stems"][i]] for i in b["idx"]]).to(s.device, torch.float32)
        if s.shape[1] != t.shape[1]:
            raise RuntimeError(f"student token {tuple(s.shape)} 와 teacher token {tuple(t.shape)} 수가 다름")
        L = trd_loss(s, t, self.margin)
        return L, float(L), {}


TEACHER_PREP = "aux_data.read_clip(T,H,W) → teacher_frames (첫 frame 빼고 bicubic, ImageNet 정규화) v1"


def teacher_fp(name, teacher_id, src, T, H, W, ds, prep=TEACHER_PREP):
    """cache 한 줄의 지문: teacher (이름·가중치 식별자) + 원 clip (aux_data manifest 의 src) + 전처리 설정."""
    d = {"teacher": name, "teacher_id": teacher_id, "clip": src, "T": T, "H": H, "W": W, "ds": ds, "prep": prep}
    if name == "vjepa2":                                     # 2026-11-17: RoPE 를 실제 patch 격자로 (옛 정사각 격자 cache 는 다시 계산)
        d["rope"] = "patch_grid_hw v1"
    return json.loads(json.dumps(d))


def cache_teacher(name, path, stems, clip_paths, out_dir, T, H, W, ds, device, batch_size=1, src=None, teacher_id=None,
                  reader=None, prep=TEACHER_PREP, px=None, lazy_cache=None):
    """clip 마다 teacher token 을 out_dir/<stem>.pt (fp16) 에 (tmp → rename). → (dict stem → tensor, dim).
    out_dir/manifest.json = stem → 지문 (teacher_fp). 지문이 같은 .pt 만 건너뛰고, 없거나 다르면 (옛 cache·다른 teacher·clip·전처리) 다시 계산.
    lazy_cache 를 주면 (--lazy_data 1) dict 대신 필요할 때 읽는 LazyTeacher 를 돌려주고, manifest 는 200 clip 마다·끝날 때만 씀
    (64,000 clip 에서 clip 마다 전체를 다시 쓰지 않게; 끊기면 기록 안 된 clip 만 다시 계산)."""
    from utils_local.jepa_reward.aux_data import read_clip
    read_clip = reader or read_clip                          # CogVideoX: cogvideox.read_clip (공식 dataset frame 규칙)
    os.makedirs(out_dir, exist_ok=True)
    Ht, Wt = teacher_size(H, W, ds, px=px or 32)
    mpath = os.path.join(out_dir, "manifest.json")
    man = json.load(open(mpath)) if os.path.exists(mpath) else {}
    fps = {s: teacher_fp(name, teacher_id, (src or {}).get(s), T, H, W, ds, prep) for s in stems}
    if px == 16 and reader is None:                          # Wan2.1 (token 격자가 Wan2.2 의 2 배): teacher 입력 크기까지 지문에 넣음. Wan2.2·CogVideoX 의 끝난 cache 지문은 그대로
        fps = {s: f"{v}|px{px}|{Ht}x{Wt}" for s, v in fps.items()}
    todo = [s for s in stems if not (os.path.exists(os.path.join(out_dir, s + ".pt")) and man.get(s) == fps[s])]
    dim = None

    def flush():
        with open(mpath + ".tmp", "w") as fm:
            json.dump(man, fm, indent=1)
        os.replace(mpath + ".tmp", mpath)
    if todo:
        stale = [s for s in todo if s in man]            # 다시 계산할 feature 의 옛 지문을 먼저 지움 (덮어쓰는 도중 끊겨도 옛 지문으로 승인되지 않게)
        for s in stale:
            man.pop(s)
        if stale:
            flush()
        clip_paths = clip_paths() if callable(clip_paths) else clip_paths
        te = Teacher(name, path, device); dim = te.dim
        n_new = 0
        for k in range(0, len(todo), batch_size):
            chunk = todo[k:k + batch_size]
            xs = []
            for s in chunk:
                fr = read_clip(clip_paths[s], T, H, W)
                if fr is None:
                    raise RuntimeError(f"[repa] {s}: frame < {T}")
                xs.append(teacher_frames(fr, Ht, Wt))
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
                f = te(torch.stack(xs).to(device)).float().cpu()
            for s, fi in zip(chunk, f):
                p = os.path.join(out_dir, s + ".pt")
                torch.save(fi.half(), p + ".tmp"); os.replace(p + ".tmp", p)
                man[s] = fps[s]
                n_new += 1
                if lazy_cache is None or n_new % 200 == 0:
                    flush()
                print(f"[repa] teacher {name} {s}: token {tuple(fi.shape)} (입력 {T - 1}×{Ht}×{Wt})", flush=True)
        del te
        if lazy_cache is not None:
            flush()
        if device.type == "cuda":
            torch.cuda.empty_cache()
    if lazy_cache is not None:
        from utils_local.lora_train.lazy_data import LazyTeacher
        feats = LazyTeacher(out_dir, lazy_cache)
        return feats, dim or feats[stems[0]].shape[-1]
    feats = {s: torch.load(os.path.join(out_dir, s + ".pt"), map_location="cpu", weights_only=True).float() for s in stems}
    return feats, dim or next(iter(feats.values())).shape[-1]
