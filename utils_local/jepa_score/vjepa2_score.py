"""JEPA-SCORE of a video clip with V-JEPA 2 (the encoder and preprocessing of vjepa2_torch.py: plain torch,
the official weights and operations, no transformers).

JEPA-SCORE(x) = sum_k log sigma_k(J_f(x))          (Balestriero et al. 2025, Eq. 5)
  f : normalized clip [T, 3, H, W] -> mean token embedding [K]   (K = hidden size, 1024 for ViT-L)
  J : Jacobian of f w.r.t. the normalized clip, shape [K, N], N = T*3*H*W

Same formula and steps as jepa_scoring.py (js_gd / ICML26 jepa-guidance):
  J = jacobian(lambda x: f(x).sum(0), x)  ->  svdvals  ->  clip(eps)  ->  log  ->  sum.
Only the score value is produced (no gradient of the score, parameters frozen), so the SVD runs under
inference_mode; autograd is used only to get the Jacobian w.r.t. the input.
Batch: samples do not interact in eval mode, so d(sum_b f_b)/dx_b gives every sample's Jacobian
from one forward and K backward passes (vectorized `chunk` output dims at a time).
"""
import time

import torch

from . import vjepa2_torch

BIG_J_BYTES = 4 * (1 << 30)  # a Jacobian above this is held on the CPU


def load_vjepa2(model_key, device, dtype=torch.float32):
    """model_key: local checkpoint dir (HF format, e.g. ckpt/original_ckpt/vjepa2-vitl-fpc64-256)."""
    if torch.cuda.is_available():
        # flash / memory-efficient SDPA backward does not support batched grad_outputs (same as jepa_scoring.py)
        torch.backends.cuda.enable_flash_sdp(False)
        torch.backends.cuda.enable_mem_efficient_sdp(False)
        torch.backends.cuda.enable_math_sdp(True)
        torch.backends.cuda.matmul.allow_tf32 = False  # keep fp32 precision for the Jacobian
        torch.backends.cudnn.allow_tf32 = False
    model = vjepa2_torch.load_model(model_key).to(device=device, dtype=dtype).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model


def load_processor(model_key):
    """The official preprocessing: short side -> crop*256/224 (292 for 256), center crop, /255, ImageNet mean/std.
    Uses <model_key>/video_preprocessor_config.json when it is there, else the defaults for the model's crop size."""
    return vjepa2_torch.VideoPreprocess.from_dir(model_key)


def preprocess(processor, frames):
    """frames: uint8 [T, 3, h, w] (one clip) -> normalized float32 [T, 3, H, W] on the CPU (the model input)."""
    return processor(frames)


def unnormalize(processor, x):
    """normalized [..., 3, H, W] -> uint8 frames (what the model saw, for the major/minor sheets)."""
    return processor.to_uint8(x)


def embed(model, x):
    """x: normalized [B, T, 3, H, W] -> mean token embedding [B, K] (encoder output after the final LayerNorm)."""
    tokens = model.get_vision_features(x.to(model.dtype))  # [B, N_tok, K]
    return tokens.float().mean(dim=1)


def batched_jacobian(model, x, chunk=8, store=None, info=None):
    """J of embed(model, .) for every sample: x [B, T, 3, H, W] -> J [B, K, N] float32.
    chunk > 0: `chunk` output dims per vectorized backward (is_grads_batched); chunk == 0: one backward per dim.
    store: device that holds J (None = x.device; "cpu" for clips whose J does not fit the GPU).
    info: dict that receives "embedding" = embed(model, x) [B, K] (float32, CPU) from the same forward pass."""
    x = x.detach().requires_grad_(True)
    B = x.shape[0]
    N = x[0].numel()
    with torch.enable_grad():
        emb = embed(model, x)  # [B, K]
        y = emb.sum(0)  # [K]
    if info is not None:
        info["embedding"] = emb.detach().float().cpu()
    del emb
    K = y.shape[0]
    J = torch.empty(B, K, N, dtype=torch.float32, device=store or x.device)
    eye = torch.eye(K, dtype=y.dtype, device=y.device)
    if chunk and chunk > 0:
        for s in range(0, K, chunk):
            e = min(s + chunk, K)
            g = torch.autograd.grad(y, x, grad_outputs=eye[s:e], retain_graph=True,
                                    is_grads_batched=True)[0]  # [c, B, T, 3, H, W]
            J[:, s:e] = g.reshape(e - s, B, N).transpose(0, 1).to(J.device, torch.float32)
            del g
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
                blk = J[:, :, s:s + step].to(dev).double()
                G += blk @ blk.transpose(1, 2)
                del blk
            lam = torch.linalg.eigvalsh(G).clamp_min(0.0)  # ascending
            return lam.sqrt().flip(-1).float()
        raise ValueError(svd)


def jacobian_bytes(model, x):
    """float32 bytes of J for the batch x [B, T, 3, H, W]."""
    return x.shape[0] * model.config.hidden_size * x[0].numel() * 4


def jepa_score(model, x, chunk=8, eps=1e-6, svd="auto", store=None, info=None):
    """x: normalized [B, T, 3, H, W] -> (score [B], singular values [B, K]).
    svd: direct | gram (see singular_values) | auto = direct when J is at most 4 GiB (B*K*N*4 bytes), else gram.
    A J above 4 GiB is held on the CPU (ViT-L at 256 px: 6.0 GiB for T=8, 12.0 GiB for T=16 per video).
    A direct SVD that runs out of GPU memory is redone as gram (J moved to the CPU), without a new Jacobian.
    info: dict that receives jacobian_s, svd_s, the svd mode used and "embedding" [B, K]."""
    sync = torch.cuda.synchronize if x.device.type == "cuda" else (lambda: None)
    big = jacobian_bytes(model, x) > BIG_J_BYTES
    if svd == "auto":
        svd = "gram" if big else "direct"
    if store is None and big and x.device.type == "cuda":
        store = "cpu"  # a big J is kept in RAM whatever the svd mode; gram moves it to the GPU block by block
    t0 = time.perf_counter()
    J = batched_jacobian(model, x, chunk=chunk, store=store, info=info)
    sync()
    t1 = time.perf_counter()
    try:
        sv = singular_values(J, svd=svd, device=x.device)
    except torch.cuda.OutOfMemoryError:
        if svd != "direct":
            raise
        sv = None
    if sv is None:  # the direct SVD did not fit next to J on the GPU: same values from J J^T with J on the CPU.
        J = J.cpu()  # Done after the except block: inside it the traceback keeps the GPU copy of J alive
        torch.cuda.empty_cache()
        svd = "gram"
        sv = singular_values(J, svd=svd, device=x.device)
    del J
    with torch.inference_mode():
        score = sv.clip(min=eps).log().sum(1)
    sync()
    if info is not None:
        info.update(jacobian_s=t1 - t0, svd_s=time.perf_counter() - t1, svd=svd)
    return score, sv
