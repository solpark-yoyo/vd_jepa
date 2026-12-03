"""JEPA-SCORE of a video (or image) with V-JEPA 2 (HF transformers VJEPA2Model).

JEPA-SCORE(x) = sum_k log sigma_k(J_f(x))          (Balestriero et al. 2025, Eq. 5)
  f : normalized clip [T, 3, H, W] -> mean token embedding [K]   (K = hidden size, 1024 for ViT-L)
  J : Jacobian of f w.r.t. the normalized clip, shape [K, N], N = T*3*H*W

Same formula and steps as jepa_scoring.py (js_gd / ICML26 jepa-guidance):
  J = jacobian(lambda x: f(x).sum(0), x)  ->  svdvals  ->  clip(eps)  ->  log  ->  sum.
Only the score value is produced (no gradient of the score), so the SVD runs under
inference_mode; autograd is used only for the Jacobian w.r.t. the input (parameters frozen).
Batch: samples do not interact in eval mode, so d(sum_b f_b)/dx_b gives every sample's Jacobian
from one forward and K backward passes (vectorized `chunk` output dims at a time).
"""
import torch
import torch.nn.functional as F

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


def load_vjepa2(model_key, device, dtype=torch.float32):
    """model_key: local checkpoint dir (HF format, e.g. ckpt/original_ckpt/vjepa2-vitl-fpc64-256)."""
    from transformers import VJEPA2Model

    if torch.cuda.is_available():
        # flash / memory-efficient SDPA backward does not support batched grad_outputs (same as jepa_scoring.py)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32 = False  # keep fp32 precision for the Jacobian
        torch.backends.cudnn.allow_tf32 = False
    model = VJEPA2Model.from_pretrained(model_key, dtype=dtype, attn_implementation="sdpa",
                                        local_files_only=True)
    model = model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def preprocess(frames, crop_size, mean=IMAGENET_MEAN, std=IMAGENET_STD):
    """frames: uint8 (0..255) or float (0..1) tensor [B, T, 3, h, w]
    -> normalized float32 [B, T, 3, crop_size, crop_size]:
    short side resized to crop_size (bilinear) then center crop (VJEPA2VideoProcessor style;
    a square input is just resized, like jepa_scoring.py)."""
    x = frames.float()
    if frames.dtype == torch.uint8:
        x = x / 255.0
    B, T, C, h, w = x.shape
    if (h, w) != (crop_size, crop_size):
        s = crop_size / min(h, w)
        nh, nw = max(crop_size, round(h * s)), max(crop_size, round(w * s))
        x = F.interpolate(x.reshape(B * T, C, h, w), size=(nh, nw), mode="bilinear", align_corners=False)
        top, left = (nh - crop_size) // 2, (nw - crop_size) // 2
        x = x[:, :, top:top + crop_size, left:left + crop_size].reshape(B, T, C, crop_size, crop_size)
    m = torch.tensor(mean, dtype=x.dtype, device=x.device).view(1, 1, 3, 1, 1)
    sd = torch.tensor(std, dtype=x.dtype, device=x.device).view(1, 1, 3, 1, 1)
    return (x - m) / sd


def embed(model, x):
    """x: normalized [B, T, 3, H, W] -> mean token embedding [B, K]. T=1 is repeated to one tubelet by the model."""
    tokens = model.get_vision_features(x.to(model.dtype))  # [B, N_tok, K]
    return tokens.float().mean(dim=1)


def batched_jacobian(model, x, chunk=16, store=None):
    """J of embed(model, .) for every sample: x [B, T, 3, H, W] -> J [B, K, N] float32.
    chunk > 0: `chunk` output dims per vectorized backward (is_grads_batched); chunk == 0: one backward per dim.
    store: device that holds J (None = x.device; "cpu" for clips whose J does not fit the GPU)."""
    x = x.detach().requires_grad_(True)
    B = x.shape[0]
    N = x[0].numel()
    with torch.enable_grad():
        y = embed(model, x).sum(0)  # [K]
    K = y.shape[0]
    J = torch.empty(B, K, N, dtype=torch.float32, device=store or x.device)
    eye = torch.eye(K, dtype=y.dtype, device=y.device)
    if chunk and chunk > 0:
        for s in range(0, K, chunk):
            e = min(s + chunk, K)
            g = torch.autograd.grad(y, x, grad_outputs=eye[s:e], retain_graph=True,
                                    is_grads_batched=True)[0]  # [c, B, T, 3, H, W]
            J[:, s:e] = g.reshape(e - s, B, N).transpose(0, 1).to(J.device, torch.float32)
    else:
        for k in range(K):
            g = torch.autograd.grad(y, x, grad_outputs=eye[k], retain_graph=True)[0]
            J[:, k] = g.reshape(B, N).to(J.device, torch.float32)
    del y
    return J


def singular_values(J, svd="direct", device=None):
    """J [B, K, N] -> singular values [B, K] (descending).
    direct: svdvals(J) in float32 (jepa_scoring.py).
    gram  : eigvalsh(J J^T) in float64 (J J^T is K x K), sigma = sqrt(lambda); blocks of columns are
            moved to `device`, so J may live on the CPU when N is large (videos)."""
    with torch.inference_mode():
        if svd == "direct":
            return torch.linalg.svdvals(J)
        if svd == "gram":
            dev = device or J.device
            B, K, N = J.shape
            G = torch.zeros(B, K, K, dtype=torch.float64, device=dev)
            step = max(1, (1 << 27) // K)  # columns per block (~1 GB of float64 per block for K=1024)
            for s in range(0, N, step):
                blk = J[:, :, s:s + step].to(dev, torch.float64)
                G += blk @ blk.transpose(1, 2)
            lam = torch.linalg.eigvalsh(G).clamp_min(0.0)  # ascending
            return lam.sqrt().flip(-1).float()
        raise ValueError(svd)


def jepa_score(model, x, chunk=16, eps=1e-6, svd="auto", store=None):
    """x: normalized [B, T, 3, H, W] -> (score [B], singular values [B, K]).
    svd auto: direct when J fits comfortably on the GPU (B*K*N*4 bytes <= 4 GB), else gram with J on the CPU."""
    B = x.shape[0]
    N = x[0].numel()
    K = model.config.hidden_size
    if svd == "auto":
        big = B * K * N * 4 > 4 * (1 << 30)
        svd = "gram" if big else "direct"
        if store is None and big and x.device.type == "cuda":
            store = "cpu"
    J = batched_jacobian(model, x, chunk=chunk, store=store)
    sv = singular_values(J, svd=svd, device=x.device)
    del J
    with torch.inference_mode():
        score = sv.clip(min=eps).log().sum(1)
    return score, sv
