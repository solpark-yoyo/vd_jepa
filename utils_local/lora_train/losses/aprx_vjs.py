"""`aprx_vjs_loss`: L = L_base + λ·(−S_k(x̂0)), S_k = 근사 VJS (V-JEPA 2 Jacobian rSVD top-k log σ 합). B3c (jepa_reward/aux.py) 와 같은 계산:
  no_grad 로 x̂0 = x_t − σ v → Wan VAE decode → JEPA frame (--jepa_T, --jepa_stride, 가운데 창) → jepa_grad.rsvd_topk_grad (envelope)
  → wan_decode_vjp → g = ∂S_k/∂x̂0 (그동안 transformer 는 CPU 로, --offload_transformer).  ∂L_vjs/∂v = sign·σ·g 이므로
  surrogate = Σ v·(sign·σ·g)/B (θ gradient 가 L_vjs 의 gradient). λ 기본 gradnorm λ0 = 0.1 (B3c 와 같음).
  frame = clamp((decode+1)/2, 0, 1): decoder VJP 에 넘기는 ∂S/∂frame 에 clamp 의 미분 (0 ≤ x ≤ 1 이면 1, 밖이면 0) 을 곱한다
  (2026-11-17 Codex 리뷰; 그 전 판은 포화 pixel 에도 gradient 를 흘림). 단 vae.decode().sample 은 이미 clamp(-1,1) 된 값이라 이 마스크는 늘 1 →
  실제 clamp 미분은 wan_decode_vjp(clamp_grad=True) 가 decoder 출력에서 한다 (2026-11-17 jepa_grad 수정; conf "clamp_grad": "decoder", 옛 "masked" 판과 구분).
  frame_index 가 frame 을 반복하면 (짧은 영상: 17 frame 에 T=16·stride 2 → 끝 frame 반복) 같은 원본 frame 의 ∂S/∂frame 을 더해서
  (merge_repeated) wan_decode_vjp 에 넘긴다 (2026-11-17 Codex r2; 그 전 판은 dict 가 마지막 항만 남겨 반복분 gradient 를 버림 →
  conf "frame_repeat": "sum" 으로 구분). jepa_reward/aux.py (B3c) 는 끝난 결과 재현을 위해 그대로.
`vjs_draft` (vjs_draft.py) 는 이 class 에서 L_base 계수만 0 (보조 항만 = B3b 의 −S_k 직접 미분 꼴).
CogVideoX (train.py --backbone cogvideox, 2026-11-17 B16): 같은 계산을 backend (ctx["bk"], lora_train/cogvideox.py) 로:
  x̂0 = √ᾱ x_t − √(1−ᾱ) v (bk.x0hat), decode = CogVideoX VAE (bk.decode; decode 출력은 clamp 되지 않아 clamp_frames 마스크가 실제로 작동),
  ∂S/∂x̂0 = bk.decode_vjp (frame batch 별, conv_cache stop-gradient 근사), surrogate 계수 = −sign·(∂x̂0/∂v)·g = sign·√(1−ᾱ)·g.
  decode·VJP 모두 tiling 없는 frame-batch 연산 (cogvideox.decode_frames). conf 에 "decode": "cogvideox_framebatch_notiling_vjp" 를 더함. Wan 경로 (ctx 에 bk 가 없거나 bk.name == "wan") 는 위 그대로."""
import torch

from utils_local.jepa_reward import jepa_grad as JG
from utils_local.jepa_reward.aux import frame_index
from utils_local.lora_train.losses.base import Loss


def clamp_frames(vid, idx):
    """vid [B, 3, F, H, W] (−1..1) → (frame [B, T, 3, H, W] = clamp((vid+1)/2, 0, 1), clamp 미분 마스크 (torch.clamp backward 와 같은 0 ≤ x ≤ 1))."""
    raw = ((vid[:, :, idx] + 1) / 2).permute(0, 2, 1, 3, 4).contiguous()
    return raw.clamp(0, 1), ((raw >= 0) & (raw <= 1)).to(raw.dtype)


def merge_repeated(gpix, idx):
    """gpix [B, T, 3, H, W] (idx 의 frame 마다) → (같은 원본 frame 끼리 더한 [B, U, 3, H, W], 겹치지 않는 frame 목록 U).
    sum_t gpix_t·∂frame_{idx[t]}/∂z = sum_u (sum_{idx[t]=u} gpix_t)·∂frame_u/∂z 라 VJP 가 정확."""
    uniq = sorted(set(int(t) for t in idx))
    pos = {u: n for n, u in enumerate(uniq)}
    out = gpix.new_zeros((gpix.shape[0], len(uniq)) + tuple(gpix.shape[2:]))
    for n, t in enumerate(idx):
        out[:, pos[int(t)]] += gpix[:, n]
    return out, uniq


def _sdp_flags():
    b = torch.backends.cuda
    return b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled()


def _set_sdp(f):
    b = torch.backends.cuda
    b.enable_flash_sdp(f[0]); b.enable_mem_efficient_sdp(f[1]); b.enable_math_sdp(f[2])


class _math_sdp:
    """V-JEPA 2 이중 미분 구간만 math SDPA (jepa_grad.load_vjepa2 가 전역으로 하던 것을 구간으로)."""

    def __enter__(self):
        self.f = _sdp_flags(); _set_sdp((False, False, True))

    def __exit__(self, *exc):
        _set_sdp(self.f)


class AprxVjsLoss(Loss):
    name = "aprx_vjs_loss"
    aux_name = "vjs"

    def __init__(self, a):
        super().__init__(a)
        self.lambda_mode = a.lambda_mode or "gradnorm"
        if self.lambda_mode not in ("fixed", "gradnorm"):
            raise SystemExit(f"[aprx_vjs] --lambda_mode 는 fixed|gradnorm: {self.lambda_mode}")
        self.lambda0 = a.lambda0 if a.lambda0 is not None else 0.1

    def _conf(self):
        a = self.a
        return {"lambda_mode": self.lambda_mode, "lambda0": self.lambda0, "k": a.k, "p": a.p, "q": a.q, "sign": a.sign,
                "jepa_T": a.jepa_T, "jepa_stride": a.jepa_stride, "base_coef": self.base_coef, "clamp_grad": "decoder",
                "frame_repeat": "sum"}

    def setup(self, ctx):
        import diffusers
        dev = ctx["dev"]
        self.bk = ctx.get("bk") if ctx.get("bk") is not None and ctx["bk"].name not in ("wan", "wan21") else None
        if self.bk is not None:
            self.vae = self.bk.load_vae(self.a.ckpt, dev)
            sdp = _sdp_flags()                                 # load_vjepa2 가 flash·mem-efficient SDPA 를 전역으로 끔 → CogVideoX attention 이
            self.vj = JG.load_vjepa2(self.a.vjepa, dev)        #   math 로 떨어지지 않게 되돌리고, V-JEPA 미분 구간에서만 math (Codex r2)
            _set_sdp(sdp)
            n_fr = (ctx["data"][0]["latents"].shape[1] - 1) * 4 + 1          # 저장 latent [C, F, h, w] (Wan 과 같은 축)
            self.idx = frame_index(n_fr, self.a.jepa_T, self.a.jepa_stride)
            if self._off(dev):
                self._models_to("cpu")
            return
        self.vae = diffusers.AutoencoderKLWan.from_pretrained(self.a.ckpt, subfolder="vae", torch_dtype=torch.float32, local_files_only=True).to(dev)
        for p in self.vae.parameters():
            p.requires_grad_(False)
        sdp = _sdp_flags()                                     # Wan attention 도 flash SDPA 그대로 (math 는 fp32 attention 이라 VRAM 이 큼)
        self.vj = JG.load_vjepa2(self.a.vjepa, dev)
        _set_sdp(sdp)
        self.mean = torch.tensor(self.vae.config.latents_mean, device=dev).view(1, -1, 1, 1, 1)
        self.std = torch.tensor(self.vae.config.latents_std, device=dev).view(1, -1, 1, 1, 1)
        n_fr = (ctx["data"][0]["latents"].shape[1] - 1) * 4 + 1
        self.idx = frame_index(n_fr, self.a.jepa_T, self.a.jepa_stride)
        if self._off(dev):
            self._models_to("cpu")

    def _off(self, dev):
        return bool(self.a.offload_transformer) and dev.type == "cuda"

    def _models_to(self, dev):
        """offload 1: VAE·V-JEPA 는 transformer 가 CPU 로 내려간 동안만 GPU 에 둠 (transformer forward 때 함께 올라가 있지 않게)."""
        self.vae.to(dev); self.vj.to(dev)

    def conf(self):
        c = self._conf()
        if getattr(self.a, "backbone", "wan") == "cogvideox":
            c["decode"] = "cogvideox_framebatch_notiling_vjp"
        return c

    def pre(self, ctx, b):
        if getattr(self, "bk", None) is not None:
            return self._pre_bk(ctx, b)
        a, tr, dev = self.a, ctx["tr"], ctx["dev"]
        tr.eval()
        with torch.no_grad():
            x0hat = b["xt"] - b["sd"] * ctx["fwd"](False)
        off = self._off(dev)
        if off:
            tr.to("cpu"); torch.cuda.empty_cache(); self._models_to(dev)
        try:
            with torch.no_grad():
                vid = self.vae.decode(x0hat * self.std + self.mean).sample
            fr, cmask = clamp_frames(vid, self.idx)
            fr.requires_grad_(True)
            del vid
            with _math_sdp():
                with torch.enable_grad():
                    xj = JG.preprocess_diff(fr)
                S, gx, _ = JG.rsvd_topk_grad(self.vj, xj.detach(), k=a.k, p=a.p, q=a.q,
                                             gen=torch.Generator(device=dev).manual_seed(a.seed * 100003 + b["step"]))
                gpix = torch.autograd.grad((xj * gx).sum(), fr)[0] * cmask    # clamp 미분 (포화 pixel 은 0)
            gu, iu = merge_repeated(gpix, self.idx)                          # 반복 frame 의 gradient 를 합침
            self.gS = JG.wan_decode_vjp(self.vae, x0hat, gu, self.mean, self.std, iu, clamp_grad=True, frame_repeat="sum")
            self.S = S
            del fr, xj, gx, gpix, cmask
        finally:
            if off:
                self._models_to("cpu"); torch.cuda.empty_cache(); tr.to(dev)
        tr.train()

    def _pre_bk(self, ctx, b):
        """backend (CogVideoX) 판: Wan pre 와 같은 순서 (no_grad x̂0 → transformer CPU → decode → S_k·∂S/∂frame → clamp 마스크·반복 합 → VJP)."""
        a, tr, dev, bk = self.a, ctx["tr"], ctx["dev"], self.bk
        tr.eval()
        with torch.no_grad():
            x0hat = bk.x0hat(b, ctx["fwd"](False))
        off = self._off(dev)
        if off:
            tr.to("cpu"); torch.cuda.empty_cache(); self._models_to(dev)
        try:
            with torch.no_grad():
                vid = bk.decode(self.vae, x0hat)
            fr, cmask = clamp_frames(vid, self.idx)
            fr.requires_grad_(True)
            del vid
            with _math_sdp():
                with torch.enable_grad():
                    xj = JG.preprocess_diff(fr)
                S, gx, _ = JG.rsvd_topk_grad(self.vj, xj.detach(), k=a.k, p=a.p, q=a.q,
                                             gen=torch.Generator(device=dev).manual_seed(a.seed * 100003 + b["step"]))
                gpix = torch.autograd.grad((xj * gx).sum(), fr)[0] * cmask
            gu, iu = merge_repeated(gpix, self.idx)
            self.gS = bk.decode_vjp(self.vae, x0hat, gu, iu)
            self.S = S
            del fr, xj, gx, gpix, cmask
        finally:
            if off:
                self._models_to("cpu"); torch.cuda.empty_cache(); tr.to(dev)
        tr.train()

    def aux(self, ctx, b, v):
        if getattr(self, "bk", None) is not None:              # ∂L_vjs/∂v = −sign·(∂x̂0/∂v)·g
            go = -self.a.sign * self.bk.dx0_dv(b) * self.gS / v.shape[0]
        else:
            go = self.a.sign * b["sd"] * self.gS / v.shape[0]
        sur = (v * go.detach()).sum()
        val = float(-self.a.sign * self.S.mean())
        extra = {"S_k": " ".join(f"{float(x):.4f}" for x in self.S)}
        self.gS = None
        return sur, val, extra
