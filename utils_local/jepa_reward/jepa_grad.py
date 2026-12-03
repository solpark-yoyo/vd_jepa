"""B3b 용 JEPA-SCORE 근사 gradient (메모리판). 출처: vd_pgml/ori_vd_pgml_0/utils_local/physical_prior/a5_jepa.py (2026-11-16 사본; 그 원본은
past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py 의 compute_jepa_gradient 를 V-JEPA 2 로 옮긴 것). V-JEPA 2 model 은 이 폴더의 utils_local.jepa_score.vjepa2_torch."""
import contextlib
import functools

import torch
import torch.nn.functional as F

from utils_local.jepa_score import vjepa2_torch as V


def math_sdpa():
    """SDPA 를 math backend 로만 (2 차 미분·batched grad_outputs 가능). CPU 의 SDPA 는 flash (for_cpu) 를 고르는데 그 backward 는
    다시 미분이 안 됨 (torch 2.5.1 CPU 에서 rsvd_topk_grad 가 RuntimeError, 2026-11-17 Codex r1). CUDA 는 load_vjepa2 가 이미
    math 만 켜 두므로 값이 같다. torch.nn.attention 이 없는 옛 torch 는 아무것도 바꾸지 않음."""
    try:
        from torch.nn.attention import SDPBackend, sdpa_kernel
    except ImportError:
        return contextlib.nullcontext()
    return sdpa_kernel(SDPBackend.MATH)


def _with_math_sdpa(fn):
    @functools.wraps(fn)
    def wrapper(*a, **kw):
        with math_sdpa():
            return fn(*a, **kw)
    return wrapper


def load_vjepa2(model_key, device):
    if torch.cuda.is_available():  # flash / mem-efficient SDPA backward 는 batched grad_outputs·2 차 미분을 못 함
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
    m = V.load_model(model_key).to(device=device, dtype=torch.float32).eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


def load_vjepa2_keep_sdp(model_key, device):
    """load_vjepa2 + 전역 SDPA 설정을 되돌림: 같은 process 의 video transformer 가 math SDPA 로 떨어져 VRAM 이 커지지 않게. V-JEPA 미분 구간은 math_sdpa 가 맡음."""
    b = torch.backends.cuda
    flags = b.flash_sdp_enabled(), b.mem_efficient_sdp_enabled(), b.math_sdp_enabled()
    try:
        return load_vjepa2(model_key, device)
    finally:
        b.enable_flash_sdp(flags[0]); b.enable_mem_efficient_sdp(flags[1]); b.enable_math_sdp(flags[2])


def preprocess_diff(frames01, crop=256):
    """frames01: float [B, T, 3, h, w] in [0, 1] (미분 가능) → V-JEPA 입력 [B, T, 3, crop, crop].
    VideoPreprocess 와 같은 단계 (짧은 변 → int(crop·256/224) bilinear antialias, 가운데 crop, ImageNet 정규화) 를 float 로."""
    B, T, C, h, w = frames01.shape
    short = int(crop * 256 / 224)
    nh, nw = (short, int(short * w / h)) if h <= w else (int(short * h / w), short)
    x = F.interpolate(frames01.reshape(B * T, C, h, w), size=(nh, nw), mode="bilinear", align_corners=False, antialias=True)
    t, l = int((nh - crop) / 2.0), int((nw - crop) / 2.0)
    x = x[..., t:t + crop, l:l + crop]
    mean = torch.tensor(V.IMAGENET_MEAN, device=x.device).view(1, 3, 1, 1)
    std = torch.tensor(V.IMAGENET_STD, device=x.device).view(1, 3, 1, 1)
    return ((x - mean) / std).reshape(B, T, C, crop, crop)


def embed(model, x):
    return model.get_vision_features(x).float().mean(dim=1)


@_with_math_sdpa
def rsvd_topk_score(model, x, k=3, p=2, q=1, gen=None, eps_fd=1e-3, eps=1e-8):
    """x: [B, T, 3, H, W] (graph 에 이어진 텐서) → (S_k [B] 미분 가능, sigmas [B, r] detach). js_gd compute_jepa_gradient 와 같은 순서."""
    B = x.shape[0]
    r = k + p
    f_base = embed(model, x)                                   # [B, K], graph 유지

    def Jv(v):                                                 # finite difference, no_grad
        with torch.no_grad():
            return (embed(model, x.detach() + eps_fd * v) - f_base.detach()) / eps_fd

    def JTu(u, create_graph=False):
        return torch.autograd.grad(f_base, x, grad_outputs=u, create_graph=create_graph, retain_graph=True)[0]

    om = torch.randn((B, r) + tuple(x.shape[1:]), device=x.device, dtype=x.dtype, generator=gen)
    om = om / (om.reshape(B, r, -1).norm(dim=2).reshape((B, r) + (1,) * (x.ndim - 1)) + eps)
    Y = torch.stack([Jv(om[:, j]) for j in range(r)], dim=2)   # [B, K, r]
    for _ in range(q):
        Y = torch.stack([Jv(JTu(Y[:, :, j].detach())) for j in range(r)], dim=2)
        Y = torch.linalg.qr(Y.float(), mode="reduced")[0]
    Q = torch.linalg.qr(Y.float(), mode="reduced")[0].detach()
    JTQ = torch.stack([JTu(Q[:, :, j], create_graph=True) for j in range(r)], dim=1).reshape(B, r, -1)
    s = torch.linalg.svdvals(JTQ.float())
    S = torch.log(torch.clamp(s[:, :k], min=eps)).sum(dim=1)
    return S, s.detach()


def jepa_score_full(model, x, chunk=8, eps=1e-6):
    """평가용 전체 JEPA-SCORE (no grad 결과): x [B, T, 3, H, W] → [B]. vd_jepa vjepa2_score.jepa_score 와 같은 계산 (J 는 GPU 에)."""
    x = x.detach().requires_grad_(True)
    B, N = x.shape[0], x[0].numel()
    with torch.enable_grad():
        y = embed(model, x).sum(0)
    K = y.shape[0]
    J = torch.empty(B, K, N, dtype=torch.float32, device=x.device)
    eye = torch.eye(K, dtype=y.dtype, device=y.device)
    for s in range(0, K, chunk):
        e = min(s + chunk, K)
        g = torch.autograd.grad(y, x, grad_outputs=eye[s:e], retain_graph=True, is_grads_batched=True)[0]
        J[:, s:e] = g.reshape(e - s, B, N).transpose(0, 1)
        del g
    with torch.inference_mode():
        sv = torch.linalg.svdvals(J)
    return torch.log(sv.clamp(min=eps)).sum(dim=1).double().cpu(), sv.float().cpu()


# ---------------------------------------------------------------- 4090 메모리판 (2026-11-16 측정: 위 rsvd_topk_score 를 그대로 미분하면
# r = k+p 개의 JᵀQ 2 차 미분 graph 를 한꺼번에 들고 있어 V-JEPA 만으로 24 GB 를 넘음 (k=3 에서도 OOM). 같은 수식을 순서만 바꿈:
#   ① Q 와 W = JᵀQ 를 graph 없이 구함 → ② S_k = Σ_{i≤k} log σ_i(W) 와 G = ∂S_k/∂W (W 를 leaf 로, 작은 svd 미분)
#   ③ ∂S_k/∂x = Σ_j ∂/∂x <Jᵀ(x) q_j, G_j>  (Q 고정 = envelope, js_gd 와 같은 gradient) 를 j 마다 하나씩 2 차 미분하고 바로 버림
#   → peak = forward 1 개 + 2 차 미분 graph 1 개.
@_with_math_sdpa
def rsvd_topk_grad(model, x, k=3, p=2, q=1, gen=None, eps_fd=1e-3, eps=1e-8):
    """x: [B, T, 3, H, W] (detach 된 값) → (S_k [B], ∂S_k/∂x [B, …], sigmas [B, r]). rsvd_topk_score 와 같은 S_k·gradient."""
    x = x.detach()
    B, r = x.shape[0], k + p

    def JTu(u):
        xx = x.clone().requires_grad_(True)
        with torch.enable_grad():
            f = embed(model, xx)
            return torch.autograd.grad(f, xx, grad_outputs=u)[0]

    with torch.no_grad():
        f0 = embed(model, x)

        def Jv(v):
            return (embed(model, x + eps_fd * v) - f0) / eps_fd
        om = torch.randn((B, r) + tuple(x.shape[1:]), device=x.device, dtype=x.dtype, generator=gen)
        om = om / (om.reshape(B, r, -1).norm(dim=2).reshape((B, r) + (1,) * (x.ndim - 1)) + eps)
        Y = torch.stack([Jv(om[:, j]) for j in range(r)], dim=2)
    for _ in range(q):
        Y = torch.stack([Jv(JTu(Y[:, :, j]).detach()) for j in range(r)], dim=2)
        Y = torch.linalg.qr(Y.float(), mode="reduced")[0]
    Q = torch.linalg.qr(Y.float(), mode="reduced")[0].detach()                  # [B, K, r]
    W = torch.stack([JTu(Q[:, :, j]) for j in range(r)], dim=1).reshape(B, r, -1).detach().requires_grad_(True)
    with torch.enable_grad():
        s = torch.linalg.svdvals(W.float())
        S = torch.log(torch.clamp(s[:, :k], min=eps)).sum(dim=1)
        G = torch.autograd.grad(S.sum(), W)[0].reshape((B, r) + tuple(x.shape[1:]))
    grad = torch.zeros_like(x)
    for j in range(r):
        xx = x.clone().requires_grad_(True)
        with torch.enable_grad():
            f = embed(model, xx)
            gj = torch.autograd.grad(f, xx, grad_outputs=Q[:, :, j], create_graph=True)[0]
            grad += torch.autograd.grad((gj * G[:, j]).sum(), xx)[0]
        del f, gj, xx
    return S.detach(), grad, s.detach()


def wan_decode_vjp(vae, z, gpix, mean, std, frame_idx, clamp_grad=False, frame_repeat="last"):
    """Wan VAE decode 의 vector-Jacobian product, latent frame 하나씩 (메모리판).
    z: 정규화 latent [B, C, F, h, w] (x̂0), gpix: ∂S/∂(frames in [0,1]) [B, T, 3, H, W] (frame_idx 의 frame 들), → ∂S/∂z.
    latent frame i 의 decode 만 grad, 앞 frame 들은 no_grad 로 causal cache 만 채움 (cache 를 통한 gradient 는 버림:
    vd_pgml backbones._decode_window_wan 의 기본 stop-gradient 와 같은 근사).
    clamp_grad: True = 공식 AutoencoderKLWan._decode 처럼 decoder 출력을 clamp(-1, 1) 한 뒤 미분 (포화 pixel 의 gradient 0).
                False (기본) = 옛 판 그대로 (clamp 없이 미분; B3b·B3c 의 끝난 결과 재현용).
    frame_repeat: "sum" = frame_idx 에 같은 frame 이 여러 번 있으면 그 gpix 를 모두 더함 (정확한 VJP).
                  "last" (기본) = 옛 판 그대로 (dict 라 마지막 항만 남음; 반복이 없으면 "sum" 과 같음).
    두 기본값은 이미 끝난 결과의 재현을 위해 옛 판이다. 새 실행은 clamp_grad=True, frame_repeat="sum" 을 넘기고 condition 에 적는다
    (2026-11-17 Codex r1; aprx_vjs_loss 는 같은 두 가지를 호출 쪽에서 이미 함: clamp_frames 마스크·merge_repeated)."""
    from diffusers.models.autoencoders.autoencoder_kl_wan import unpatchify
    if frame_repeat not in ("last", "sum"):
        raise ValueError(f"frame_repeat must be 'last' or 'sum', got {frame_repeat!r}")
    zz = (z.detach() * std + mean)
    F_ = zz.shape[2]
    if frame_repeat == "sum":
        want = {}
        for n, t in enumerate(frame_idx):
            want.setdefault(int(t), []).append(n)
    else:
        want = {int(t): [n] for n, t in enumerate(frame_idx)}
    gz = torch.zeros_like(zz)
    for i in range(F_):
        lo = 0 if i == 0 else 1 + 4 * (i - 1)                                    # 이 latent frame 이 만드는 frame 범위
        span = [t for t in range(lo, lo + (1 if i == 0 else 4)) if t in want]
        if not span:
            continue
        vae.clear_cache()
        try:
            with torch.no_grad():
                for j in range(i):
                    vae._conv_idx = [0]
                    vae.decoder(vae.post_quant_conv(zz[:, :, j:j + 1]), feat_cache=vae._feat_map, feat_idx=vae._conv_idx,
                                **({"first_chunk": True} if j == 0 else {}))
            zi = zz[:, :, i:i + 1].clone().requires_grad_(True)
            with torch.enable_grad():
                vae._conv_idx = [0]
                out = vae.decoder(vae.post_quant_conv(zi), feat_cache=vae._feat_map, feat_idx=vae._conv_idx,
                                  **({"first_chunk": True} if i == 0 else {}))
                if vae.config.patch_size is not None:
                    out = unpatchify(out, patch_size=vae.config.patch_size)
                if clamp_grad:
                    out = torch.clamp(out, min=-1.0, max=1.0)                    # 공식 _decode 의 clamp
                sel = torch.stack([out[:, :, t - lo] for t in span], dim=1) * 0.5        # [-1,1] → [0,1] 의 미분 0.5
                g = torch.stack([gpix[:, want[t][0]] if len(want[t]) == 1 else sum(gpix[:, n] for n in want[t]) for t in span], dim=1)
                gz[:, :, i:i + 1] = torch.autograd.grad((sel * g).sum(), zi)[0]
        finally:
            vae.clear_cache()
    return gz * std                                                              # ∂/∂(정규화 latent) = ∂/∂zz · std
