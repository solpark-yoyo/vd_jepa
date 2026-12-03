# B5 용 복사본 (2026-11-16): 출처 vd_pgml/ori_vd_pgml_0/utils_local/motion_loss/losses.py (md5 e33ea63206d7…), 내용은 고치지 않음.
#   B5 는 lpmc_translation_loss · pgml_translation_loss · luma 만 씀. ROOT 밖 import 를 하지 않으려고 복사 (원본이 바뀌어도 따라가지 않음).
"""Translation motion loss 두 가지. 입력 V: (B,C,T,H,W) 실수 (pixel 이면 [0,1], latent 이면 정규화 latent). 전 구간 미분 가능, fp32.

1. pgml_translation_loss — PGML (Xue et al., ICML 2026 accepted; arXiv 2506.02244v2 §3.2·3.4, App.A.1, A.6, B.1, C, D.1, Table 9):
   window(K=16 frame) 마다 V̂ = DFT_t{ hann[t] · DFT_xy{ V − c } } → E = Σ_c |V̂|² → 축별 대칭 low-pass cube (ϱ=0.3)
   → gate g_E = σ(f(E/E_max − τ_E)), f=10, τ_E=0.1 → WLS  A_i=(ω_x,ω_y,1), b_i=−ω_t, ridge λ=1e-3 (detach 없음, FP32)
   → L_trans = Σ W r² / Σ W, window 평균.
   논문에 없어 정한 것 (인자로 바꿀 수 있음):
   - centering c (center): 기본 "mean" = window·channel 별 평균. 논문 식은 c = ½ ("half"). ½ 이면 평균 밝기가 0.5 에서 먼 영상에서
     Hann window 가 평균을 ω_t ≠ 0 bin 으로 새게 해서 같은 움직임이라도 loss 가 밝기에 따라 달라짐 (2026-11-04 합성 확인).
     논문 Table 10 은 밝기 변화에 loss 가 거의 안 변한다고 보고하므로 "mean" 을 기본으로 둠.
   - ω 단위 = rad/sample (coord_unit). 이 단위에서 등속 이동 loss 가 약 0.05 로 논문 Table 10·14 (0.05–0.17) 와 같은 크기.
   - W = g_E·E (App.B.1 w_i=g_iE_i, weight_mode), bin 평균 1 로 정규화한 뒤 ridge 를 더함.
   - low-pass 는 DC 중심 ± h bin (h = round(ϱn/2), 최소 1) 대칭. ± 대칭 스펙트럼이라 b_0 ≈ 0.
   - window: K=16 (논문 §4.1). T > K 면 n = ceil(T/K) 개 window 를 고르게 놓아 (겹침 허용, 이웃 window 겹침 < K) 모든 frame 을 덮고
     window 평균. T ≤ K 면 전체 하나. (예전 round(T/K) 는 T=17–23 의 뒤 frame·T=40 의 가운데 frame 을 빼먹었음, review.)
     window 가 5 frame 보다 짧으면 경고: 대칭 Hann 이 양 끝 frame 을 0 으로 해서 T=2 는 loss 0·gradient 0, T=3 은 내용과 무관한
     상수 2.924, T ≤ 9 는 속도가 10% 넘게 작게 나옴 (review 측정). 학습 (train_lora) 은 5 frame 미만이면 시작 전에 멈춤.
   - 절대 energy 하한 energy_floor=1e-8: centred window 의 평균 제곱 (B 별) 이 이보다 작으면 그 window 는 weight 0 → loss 0, gradient 0.
     상수 영상 (예: 0.3) 은 centering 뒤 float32 반올림 오차만 남는데 Hann 누설로 loss 0.0533, |grad| 6.8e3 (64²)·3.4e3 (128²) 이 나옴
     (review·2026-11-04 재측정). 하한은 그것만 막음 (pixel [0,1] 이면 std < 1e-4). 대비가 낮을 뿐인 crop 은 그대로: 논문 식
     Σ W r²/Σ W 가 정확히 scale 불변이라 gradient 가 1/대비 로 커짐 (std 로 나눠도 그대로라 그런 정규화는 안 함) → contrast_c0.
   - contrast_c0 (기본 None = 논문 그대로): window loss × c²/(c²+c0²), c² = centred window 평균 제곱 (B 별, detach). 대비가 c0 보다
     낮은 window 의 loss·gradient 를 줄임 (review 권고: pixel [0,1] 0.01, 정규화 latent 0.05). pgml_full rotation·scale 에도 같은 인자.

2. lpmc_translation_loss — 노션 '설계 후보 · Local Phase–Motion Consistency' (Fleet & Jepson 1990, Wadhwa 2013·2017 기반, 우리 설계):
   C_{j,t} = A e^{iφ} (주파수 영역 analytic filter: log-Gabor × cos^n half-plane, S scale × K 방향) → d_j = arg[C_{t+1} C_t*],
   g_j = ∇φ = Im(C* ∂C)/|C|² (∂C 는 주파수 영역 미분, wrap 없음), 두 frame 평균
   → fit band 로 위치별 û = argmin Σ_{j,c} w (d_j + g_jᵀu)² + λ‖u‖² (2×2 닫힌꼴, channel 끼리 û 공유)
   → held-out band 에서 r = Σ w [1 − cos(d_j + g_jᵀû)] / Σ w → 유효 위치·frame pair 평균 = R_local.
   band 분할: (scale + orientation) 짝수 = fit, 홀수 = eval. symmetric=True 면 둘을 바꾼 값과 평균.
   노션 원식 (refine="none") 은 같은 위치끼리 위상차라 작은 변위에서만 맞음: 등속 이동 u = (v, 0.3v) (주기 경계, seed 2 개) 인데
   기본 4 scale 에서 v = 1 px/frame 0.016, 2 px 0.19–0.20, 4 px 0.46–0.47 (3 scale 이면 0.022 / 0.25–0.26 / 0.57; 128²·9 frame,
   2026-11-04 측정. 단위 방향 0·90·±45° × seed 2 개·비주기 crop 이면 0.013–0.014 / 0.165–0.175 / 0.440–0.455).
   그래서 기본 refine="warp": coarse scale 부터 풀고, 다음 scale 은 frame t+1 응답을 앞에서 구한 û 만큼
   옮긴 위치 p+û 에서 읽어 남은 작은 위상차로 풂 (phase 기반 coarse-to-fine). 평가 band 도 최종 û 로 옮겨 읽음.
   등속 이동 loss (128² 비주기 crop·9 frame·4 scale, 방향 0·45·135·270° × seed 2 개, 2026-11-04 측정): 2 px/frame 까지 ≤ 0.0013,
   4 px 0.004–0.005, 6 px 0.011–0.016, 8 px 0.03–0.05 (방향 0·90·±45° 면 0.035–0.055; 속도와 함께 조금씩 커짐 → 빠른 내용에
   약한 감속 gradient), 무관한 frame 0.440–0.450 (frame seed 묶음 5 개).
   유효 범위: 가장 coarse scale 파장 λ_c 에서 |u| ≲ λ_c/4 (r0=0.25, 4 scale 이면 8 px/frame. 격자에 안 맞는 scale 은 자동으로 빠짐).
   안정화: 저진폭 위치 제외, scale 별 경계 제외 (½ 파장), 조건수 낮은 위치 제외 (aperture), w 는 기본 detach.
   성질: 위상만 보므로 밝기 깜빡임 (flicker) 은 벌하지 않음. 국소 평행이동만 보므로 회전·여러 물체 움직임도 거의 벌하지 않음.
"""
import math
import warnings

import torch


def _to32(V):
    return V.float() if V.dtype != torch.float32 else V


# ---------------------------------------------------------------- PGML
def _lowpass_slice(n, rho):
    """fftshift 된 축 (DC = n//2) 에서 DC 중심 대칭 2h+1 개. h = round(ϱn/2), 최소 1, 최대 (n−1)//2."""
    c = n // 2
    h = min(max(1, int(round(rho * n / 2))), (n - 1) // 2)
    return c - h, c + h + 1


MIN_WINDOW = 5      # 이보다 짧은 translation window 는 경고 (모듈 docstring)


def _windows(T, K):
    """T frame 에서 길이 K window 시작·끝 목록. K 가 없거나 T ≤ K 면 전체 하나.
    T > K: n = ceil(T/K) 개, 시작 round(i(T−K)/(n−1)) → 첫 window 0 부터, 마지막은 T 에서 끝, 이웃 간격 ≤ K 라 모든 frame 을 덮음."""
    if not K or T <= K:
        return [(0, T)]
    n = -(-T // K)
    return [(int(round(i * (T - K) / (n - 1))), int(round(i * (T - K) / (n - 1))) + K) for i in range(n)]


def contrast_gate(x, c0):
    """centred window x (B,C,T,H,W) → c²/(c²+c0²) (B,), c² = 평균 제곱. detach (미분 가능한 계수는 대비를 낮추는 쪽으로 밀어서 안 씀)."""
    c2 = x.detach().pow(2).mean(dim=(1, 2, 3, 4))
    return c2 / (c2 + float(c0) ** 2)


def _center(V, center):
    if center == "mean":
        return V - V.mean(dim=(2, 3, 4), keepdim=True)
    if center == "half":
        return V - 0.5
    if center == "none":
        return V
    raise ValueError(f"center={center}")


def _pgml_window(x, rho, tau_E, f, ridge, eps, coord_unit, weight_mode, exclude_dc, energy_floor=0.0):
    B, C, T, H, W = x.shape
    keep = None                                                       # 영상 (B) mask. bin mask 는 bin_keep (v5.10: 예전엔 exclude_dc 가 keep 을 덮어씀)
    if energy_floor:                                                  # 사실상 상수인 window → weight 0 (loss 0, gradient 0)
        keep = (x.detach().pow(2).mean(dim=(1, 2, 3, 4)) >= energy_floor).to(x.dtype)
        x = x * keep.view(-1, 1, 1, 1, 1)
    S = torch.fft.fft2(x, dim=(-2, -1))
    hann = torch.hann_window(T, periodic=False, device=x.device, dtype=x.dtype).view(1, 1, T, 1, 1)
    Vh = torch.fft.fft(S * hann, dim=2)
    E = (Vh.real ** 2 + Vh.imag ** 2).sum(1)                         # (B,T,H,W), channel 별 energy 합 (App.A.1)
    E = torch.fft.fftshift(E, dim=(1, 2, 3))
    scale = 2 * math.pi if coord_unit == "radian" else 1.0
    wt = torch.fft.fftshift(torch.fft.fftfreq(T, device=x.device)).to(x.dtype) * scale
    wy = torch.fft.fftshift(torch.fft.fftfreq(H, device=x.device)).to(x.dtype) * scale
    wx = torch.fft.fftshift(torch.fft.fftfreq(W, device=x.device)).to(x.dtype) * scale
    t0, t1 = _lowpass_slice(T, rho)
    y0, y1 = _lowpass_slice(H, rho)
    x0, x1 = _lowpass_slice(W, rho)
    E = E[:, t0:t1, y0:y1, x0:x1]
    gt, gy, gx = torch.meshgrid(wt[t0:t1], wy[y0:y1], wx[x0:x1], indexing="ij")
    gt, gy, gx = gt.reshape(-1), gy.reshape(-1), gx.reshape(-1)
    E = E.reshape(B, -1)
    if exclude_dc:
        bin_keep = ~((gt == 0) & (gy == 0) & (gx == 0))
        gt, gy, gx, E = gt[bin_keep], gy[bin_keep], gx[bin_keep], E[:, bin_keep]
    emax = E.amax(1, keepdim=True) + eps
    gate = torch.sigmoid(f * (E / emax - tau_E))
    w = gate * E if weight_mode == "gate_energy" else gate           # (B,N)
    if keep is not None:
        w = w * keep[:, None]
    w = w / (w.mean(1, keepdim=True) + eps)
    A = torch.stack([gx, gy, torch.ones_like(gx)], 1)                 # (N,3)
    b = -gt
    AtWA = torch.einsum("bn,ni,nj->bij", w, A, A) + (ridge + eps) * torch.eye(3, device=x.device, dtype=x.dtype)
    AtWb = torch.einsum("bn,ni,n->bi", w, A, b)
    try:
        beta = torch.linalg.solve(AtWA, AtWb)
    except RuntimeError:                                              # 논문: pseudo-inverse fallback
        beta = (torch.linalg.pinv(AtWA) @ AtWb.unsqueeze(-1)).squeeze(-1)
    r = torch.einsum("ni,bi->bn", A, beta) - b
    den = w.sum(1) + eps
    per = (w * r ** 2).sum(1) / den
    base = (w * b ** 2).sum(1) / den
    return per, base, beta, int(gt.numel())


def pgml_translation_loss(V, rho=0.3, tau_E=0.1, f=10.0, ridge=1e-3, eps=1e-8, center="mean", coord_unit="radian",
                          weight_mode="gate_energy", exclude_dc=False, window=16, subtract_half=None, energy_floor=1e-8,
                          contrast_c0=None):
    """→ dict(loss (scalar, 배치 평균), loss_rel, per_video, v_x, v_y, b_0 (window 평균), n_bins, n_windows).
    v 는 sample/frame 단위. subtract_half 는 이전 인자 (True → center="half", False → center="none").
    energy_floor (0 이면 끔)·contrast_c0 (None 이면 끔) 는 모듈 docstring. 안에서 autocast 를 끔 (WLS 를 FP32 로)."""
    if subtract_half is not None:
        center = "half" if subtract_half else "none"
    V = _to32(V)
    T = V.shape[2]
    pers, rels, betas, n_bins = [], [], [], 0
    wins = _windows(T, window)
    if min(e - s for s, e in wins) < MIN_WINDOW:
        warnings.warn(f"PGML translation window {min(e - s for s, e in wins)} frame < {MIN_WINDOW}: the loss degenerates because of the symmetric Hann window "
                      f"(T=2 → 0, T=3 → constant, shorter windows underestimate the speed more)", stacklevel=2)
    with torch.autocast(device_type=V.device.type, enabled=False):
        for s, e in wins:
            x = _center(V[:, :, s:e], center)
            per, base, beta, n_bins = _pgml_window(x, rho, tau_E, f, ridge, eps, coord_unit, weight_mode, exclude_dc, energy_floor)
            rels.append(per / (base + eps))
            pers.append(per * contrast_gate(x, contrast_c0) if contrast_c0 is not None else per)
            betas.append(beta)
    per = torch.stack(pers).mean(0)
    rel = torch.stack(rels).mean(0)
    beta = torch.stack(betas).mean(0).detach()
    return {"loss": per.mean(), "loss_rel": rel.mean(), "per_video": per, "v_x": beta[:, 0], "v_y": beta[:, 1], "b_0": beta[:, 2],
            "n_bins": n_bins, "n_windows": len(wins)}


# ---------------------------------------------------------------- LPMC
def steerable_bank(H, W, n_scales=3, n_orient=4, r0=0.25, bw=0.55, n=3, device="cpu", dtype=torch.float32):
    """주파수 영역 analytic filter (S·K, H, W). 반지름 log-Gaussian (octave 간격), 방향 cos^n half-plane.
    r0 는 가장 고주파 scale 의 중심 (cycles/sample). 격자에 안 맞는 저주파 scale 은 자동으로 뺌."""
    fy = torch.fft.fftfreq(H, device=device).to(dtype).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=device).to(dtype).view(1, -1)
    r = torch.sqrt(fy ** 2 + fx ** 2)
    th = torch.atan2(fy.expand(H, W), fx.expand(H, W))
    out, keys = [], []
    fmin = 2.0 / min(H, W)
    for s in range(n_scales):
        rc = r0 / 2 ** s
        if rc < fmin:
            continue
        radial = torch.exp(-(torch.log(r.clamp_min(1e-9) / rc)) ** 2 / (2 * bw ** 2))
        radial[0, 0] = 0.0
        for k in range(n_orient):
            d = torch.cos(th - math.pi * k / n_orient)
            out.append(radial * d.clamp_min(0.0) ** n)
            keys.append((s, k))
    if not out:
        raise ValueError(f"H,W={H},{W}: no scale fits (r0={r0}, n_scales={n_scales})")
    return torch.stack(out), keys


def _safe_angle(z, valid):
    """저진폭 위치는 1 로 바꿔 atan2 의 큰 gradient 를 막음."""
    z = torch.where(valid, z, torch.ones_like(z))
    return torch.atan2(z.imag, z.real)


def _responses(F, Hf, fy, fx):
    """F = fft2(V) (B,C,T,H,W), Hf (H,W) → (C, ∂_yC, ∂_xC). ∂ 는 주파수 영역 미분 (rad/sample, wrap 없음)."""
    G = F * Hf
    return (torch.fft.ifft2(G, dim=(-2, -1)), torch.fft.ifft2(G * ((2j * math.pi) * fy), dim=(-2, -1)),
            torch.fft.ifft2(G * ((2j * math.pi) * fx), dim=(-2, -1)))


def _phase_grad(R, ok):
    """∇φ = Im(C* ∂C)/|C|² (저진폭 위치는 0)."""
    C, Cy, Cx = R
    den = torch.where(ok, C.real ** 2 + C.imag ** 2, torch.ones_like(C.real))
    gy = torch.where(ok, (C.conj() * Cy).imag / den, torch.zeros_like(den))
    gx = torch.where(ok, (C.conj() * Cx).imag / den, torch.zeros_like(den))
    return gy, gx


def _pair(R0, R1, thr, mask):
    """frame t 응답 R0, frame t+1 응답 R1 (같은 위치에 맞춘 것) → d = arg[C1 C0*], g = 두 frame ∇φ 평균, w = A0·A1·mask."""
    A0, A1 = R0[0].abs(), R1[0].abs()
    ok0, ok1 = A0 > thr, A1 > thr
    ok = ok0 & ok1
    d = _safe_angle(R1[0] * R0[0].conj(), ok)
    gy0, gx0 = _phase_grad(R0, ok0)
    gy1, gx1 = _phase_grad(R1, ok1)
    return d, 0.5 * (gy0 + gy1), 0.5 * (gx0 + gx1), A0 * A1 * ok * mask


def _border_mask(H, W, m, device, dtype):
    mk = torch.zeros(H, W, device=device, dtype=dtype)
    mk[m:H - m, m:W - m] = 1.0
    return mk


def _warp_resp(R, ux, uy, kx, ky, m):
    """frame t+1 응답 R = (C, ∂_yC, ∂_xC) (B,Ch,T1,H,W) 를 p + û(p) 에서 읽음 (û detach, (B,1|Ch,T1,H,W)).
    중심 주파수 k = (kx, ky) rad/sample 로 demodulate → bicubic 보간 → 다시 modulate (진동 신호 보간 오차를 줄임).
    → (warp 된 R, mask: p+û 가 경계 m 안쪽인지)."""
    C0 = R[0]
    B, Ch, T1, H, W = C0.shape
    dev, dt = C0.real.device, C0.real.dtype
    ys = torch.arange(H, device=dev, dtype=dt).view(H, 1)
    xs = torch.arange(W, device=dev, dtype=dt).view(1, W)
    demod = torch.exp(-1j * (kx * xs + ky * ys))                                  # (H,W)
    px, py = (xs + ux).expand(B, Ch, T1, H, W), (ys + uy).expand(B, Ch, T1, H, W)
    inside = ((px >= m) & (px <= W - 1 - m) & (py >= m) & (py <= H - 1 - m)).to(dt)
    grid = torch.stack([2 * px / max(W - 1, 1) - 1, 2 * py / max(H - 1, 1) - 1], -1).reshape(B * Ch * T1, H, W, 2)
    x = torch.stack([t for c in R for t in ((c * demod).real, (c * demod).imag)], 3)   # (B,Ch,T1,6,H,W)
    x = torch.nn.functional.grid_sample(x.reshape(B * Ch * T1, 6, H, W), grid, mode="bicubic", padding_mode="border",
                                        align_corners=True).reshape(B, Ch, T1, 6, H, W)
    remod = torch.exp(1j * (kx * px + ky * py))
    return tuple(torch.complex(x[:, :, :, 2 * i], x[:, :, :, 2 * i + 1]) * remod for i in range(3)), inside


def _blur(x, sigma):
    """(…,H,W) 주기 경계 Gaussian blur (σ px)."""
    if sigma <= 0:
        return x
    H, W = x.shape[-2:]
    fy = torch.fft.fftfreq(H, device=x.device).to(x.dtype).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=x.device).to(x.dtype).view(1, -1)
    g = torch.exp(-2 * (math.pi * sigma) ** 2 * (fy ** 2 + fx ** 2))
    return torch.fft.ifft2(torch.fft.fft2(x, dim=(-2, -1)) * g, dim=(-2, -1)).real


def _solve2(a11, a12, a22, b1, b2, ridge, eps):
    tr = a11 + a22
    lam = ridge * tr.detach().mean(dim=(-3, -2, -1), keepdim=True) + eps
    det = (a11 + lam) * (a22 + lam) - a12 * a12
    ux = ((a22 + lam) * b1 - a12 * b2) / det
    uy = ((a11 + lam) * b2 - a12 * b1) / det
    return ux, uy


def lpmc_translation_loss(V, n_scales=4, n_orient=4, r0=0.25, bw=0.55, n=3, ridge=1e-3, amp_rel=0.02, margin=2, margin_wl=0.5,
                          cond_min=0.01, symmetric=True, detach_weights=True, refine="warp", warp_sigma=0.25,
                          share_channels=True, eps=1e-8):
    """→ dict(loss, valid_frac, u_mag (평균 |û| sample/frame), per_video, n_bands).
    refine: "warp" (기본) = coarse→fine 로 앞 scale 의 û 만큼 frame t+1 응답을 옮겨 읽고 (p+û) 남은 작은 위상차로 풂,
            평가 band 도 최종 û 로 옮겨 읽음. "none" = 같은 위치끼리 위상차 (노션 원식, 작은 변위에서만 맞음).
    margin_wl: scale 별 경계 제외 폭 = max(margin, ceil(margin_wl·파장)) px (FFT 주기 경계 영향 제외).
    warp_sigma: warp 에 쓰는 중간 û 는 정규방정식을 σ = warp_sigma·파장 으로 blur 해서 풂 (Lucas–Kanade 식 안정화, 최종 û 는 위치별).
    share_channels: û 를 channel 끼리 공유 (정규방정식을 channel 합). 가중치·진폭 임계값은 band 마다 영상 단위 (channel 포함)."""
    if refine not in ("warp", "none"):
        raise ValueError(f"refine={refine}")
    V = _to32(V)
    B, Ch, T, H, W = V.shape
    if T < 2:
        raise ValueError("T >= 2 required")
    bank, keys = steerable_bank(H, W, n_scales, n_orient, r0, bw, n, V.device, V.dtype)
    fy = torch.fft.fftfreq(H, device=V.device).to(V.dtype).view(-1, 1)
    fx = torch.fft.fftfreq(W, device=V.device).to(V.dtype).view(1, -1)
    F = torch.fft.fft2(V, dim=(-2, -1))
    R = [_responses(F, bank[i], fy, fx) for i in range(len(bank))]
    thr = [amp_rel * r[0].abs().detach().amax(dim=(-4, -3, -2, -1), keepdim=True) for r in R]
    R0 = [tuple(x[:, :, :-1] for x in r) for r in R]
    R1 = [tuple(x[:, :, 1:] for x in r) for r in R]
    lam_px = {s: 2 ** s / r0 for s in {k[0] for k in keys}}                       # scale 별 파장 (px)
    mpx = {s: min(max(margin, int(math.ceil(margin_wl * l))), min(H, W) // 4) for s, l in lam_px.items()}
    masks = {s: _border_mask(H, W, m, V.device, V.dtype) for s, m in mpx.items()}
    kvec = [(2 * math.pi * r0 / 2 ** s * math.cos(math.pi * k / n_orient), 2 * math.pi * r0 / 2 ** s * math.sin(math.pi * k / n_orient))
            for s, k in keys]
    scales = sorted(lam_px, reverse=True)                                           # coarse (큰 s) → fine

    def norm_w(w):
        w = w / (w.detach().mean(dim=(-4, -3, -2, -1), keepdim=True) + eps)
        return w.detach() if detach_weights else w

    def red(x):
        return x.sum(1, keepdim=True) if share_channels else x

    def terms_for(i, u):
        """band i 의 (d_eff, g_y, g_x, w). u = 앞에서 구한 û (detach) 또는 None."""
        s = keys[i][0]
        if u is None or refine == "none":
            return _pair(R0[i], R1[i], thr[i], masks[s])
        ux, uy = u
        Rw, inside = _warp_resp(R1[i], ux, uy, kvec[i][0], kvec[i][1], mpx[s])
        d, gy, gx, w = _pair(R0[i], Rw, thr[i], masks[s] * inside)
        return d - (gx * ux + gy * uy), gy, gx, w                                    # d_eff: 전체 u 기준 위상차

    def one_split(p):
        acc = None
        for s in scales:
            idx = [i for i, (ss, k) in enumerate(keys) if ss == s and (ss + k) % 2 == p]
            if not idx:
                continue
            u_prev = None
            if acc is not None and refine == "warp":
                sg = warp_sigma * lam_px[s]
                u_prev = tuple(x.detach() for x in _solve2(*[_blur(a.detach(), sg) for a in acc], ridge, eps))
            for i in idx:
                d, gy, gx, w = terms_for(i, u_prev)
                w = norm_w(w)
                t = (red(w * gx * gx), red(w * gx * gy), red(w * gy * gy), red(-w * gx * d), red(-w * gy * d))
                acc = t if acc is None else tuple(a + b for a, b in zip(acc, t))
        ux, uy = _solve2(*acc, ridge, eps)
        a11, a12, a22 = acc[:3]
        tr = a11 + a22
        good = ((4 * (a11 * a22 - a12 * a12) / (tr * tr + eps)).detach() > cond_min).to(V.dtype)   # aperture 문제 위치 제외
        u_eval = (ux.detach(), uy.detach()) if refine == "warp" else None
        num = den = 0.0
        for i, (s, k) in enumerate(keys):
            if (s + k) % 2 == p:
                continue
            d, gy, gx, w = terms_for(i, u_eval)
            ph = d + gx * ux + gy * uy              # warp: = 옮겨 읽은 뒤 남은 위상차 + gᵀ(û − sg(û)) → 값은 남은 위상차, gradient 는 û 로도 흐름
            w = norm_w(w) * good
            num = num + w * (1.0 - torch.cos(ph))
            den = den + w
        per = num.sum(dim=(1, 2, 3, 4)) / (den.sum(dim=(1, 2, 3, 4)) + eps)
        mag = (torch.sqrt(ux.detach() ** 2 + uy.detach() ** 2 + eps) * good).sum() / (good.sum() + eps)
        return per, good.mean(), mag

    p0, v0, m0 = one_split(0)
    if symmetric:
        p1, v1, m1 = one_split(1)
        per, valid, mag = 0.5 * (p0 + p1), 0.5 * (v0 + v1), 0.5 * (m0 + m1)
    else:
        per, valid, mag = p0, v0, m0
    return {"loss": per.mean(), "per_video": per, "valid_frac": valid.detach(), "u_mag": mag, "n_bands": len(keys)}


def luma(frames):
    """(B,3,T,H,W) [0,1] → (B,1,T,H,W)."""
    w = torch.tensor([0.299, 0.587, 0.114], device=frames.device, dtype=frames.dtype).view(1, 3, 1, 1, 1)
    return (frames * w).sum(1, keepdim=True)


# train_lora arm 이름 → translation loss ("pgml" 은 이제 pgml_full composite, "lpmc" 는 "lpmc_trans" 로 바뀜)
LOSSES = {"trans": pgml_translation_loss, "lpmc_trans": lpmc_translation_loss}
