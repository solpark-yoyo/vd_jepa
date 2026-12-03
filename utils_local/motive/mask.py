"""motion mask (MOTIVE §3, Eq.13–14): AllTracker 변위 → 크기 M → 전역 min-max → Wan2.2 latent grid. 순수 함수 (torch, CPU·GPU).

  flows [F, H, W, 2] = frame 0 → frame f 의 dense 변위 (AllTracker forward_sliding; frame 0 은 0).
  mode 'track0' (논문 §3.4): M_f = ‖D_f‖ (D_0 = 0 으로 둠).  'delta': M_f = ‖D_f − D_{f−1}‖ (M_0 = 0).
  'pair' (§2.1, 기본): flows[f] = backward flow_{f→f−1} (frame f 좌표), flows[0] = flow_{0→1} → M_f = ‖flows[f]‖ (frame 0 도 그대로).
  track0·delta 는 frame 0 좌표 (출발 위치) 의 값이라 비권장.
  minmax: (M − min) / (max − min + ζ) (clip 전체에서 한 번; ζ = 1e-6; 상수 입력 → 0).
  to_latent: Wan2.2 causal VAE 의 시간 묶음 (latent 0 ← frame 0, latent k ← frame 4k−3..4k) 평균 → 공간 bilinear (align_corners=False).
"""
import torch
import torch.nn.functional as Fn


def minmax(M, zeta=1e-6):
    M = M.float()
    lo, hi = M.min(), M.max()
    return (M - lo) / (hi - lo + zeta)


def latent_frame_groups(F, F_lat):
    """→ [[0], [1,2,3,4], [5..8], …] (F = 4·(F_lat−1)+1 이어야 함)."""
    if F != 4 * (F_lat - 1) + 1:
        raise ValueError(f"[mask] F={F}, F_lat={F_lat}: Wan2.2 VAE 는 F = 4·(F_lat−1)+1")
    return [[0]] + [list(range(4 * k - 3, 4 * k + 1)) for k in range(1, F_lat)]


def to_latent(Wm, F_lat, h, w):
    """Wm [F, H, W] → [F_lat, h, w] (시간 묶음 평균 → 공간 bilinear)."""
    g = latent_frame_groups(Wm.shape[0], F_lat)
    x = torch.stack([Wm[i].float().mean(0) for i in g])                # [F_lat, H, W]
    return Fn.interpolate(x[None], size=(h, w), mode="bilinear", align_corners=False)[0]


def magnitude(flows, mode="track0"):
    """flows [F, H, W, 2] → M [F, H, W] (mode 설명은 모듈 docstring)."""
    D = flows.float().clone()
    if mode == "pair":
        return D.norm(dim=-1)
    D[0] = 0
    if mode == "track0":
        return D.norm(dim=-1)
    if mode == "delta":
        M = torch.zeros(D.shape[:3], dtype=torch.float32, device=D.device)
        M[1:] = (D[1:] - D[:-1]).norm(dim=-1)
        return M
    raise ValueError(f"[mask] flow mode {mode!r} (track0|delta|pair)")


def motion_mask(flows, mode, F_lat, h, w, zeta=1e-6):
    """→ (mask [F_lat, h, w] ∈ [0,1], {mag_mean, mag_min, mag_max} = 정규화 전 M 의 통계)."""
    M = magnitude(flows, mode)
    st = {"mag_mean": float(M.mean()), "mag_min": float(M.min()), "mag_max": float(M.max())}
    return to_latent(minmax(M, zeta), F_lat, h, w), st
