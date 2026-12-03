# B14 용 복사본 (2026-11-17): 출처 vd_pgml/ori_vd_pgml_0/utils_local/motion_loss/pgml_full.py (md5 427cfe1bddca…), 내용은 고치지 않음.
#   바꾼 것은 import 한 줄뿐: utils_local.motion_loss.losses → utils_local.physical_aware.b5_losses (같은 losses.py 의 복사본, md5 e33ea63206d7…).
"""PGML rotation·scaling loss 와 composite (Xue et al., ICML 2026 accepted; §3.3–3.5, App.A.4–A.6, A.8, B.6, D.2, Table 9).
입력 V: (B,C,T,H,W) 실수 (pixel [0,1] 또는 정규화 latent). 안에서 fp32·autocast 끔, 전 구간 미분 가능, 영상별 독립 (영상 하나의 loss 는 그 영상만 봄).
translation 과 같은 window (losses._windows, K=16) 마다 x = _center(V) (기본 "mean") 로 계산해 window 평균.
공통: S = fftshift(fft2(x)) 를 low-pass 상자 (losses._lowpass_slice, ϱ=0.3, DC ± h bin) 로 자르고 DC bin 은 0.
      ρ 는 cycles/sample, ρ_max = min(h_y/H, h_x/W) (상자 안에 들어가는 가장 큰 원), ρ_lo = max(1/H, 1/W).

1. pgml_rotation_loss: L_rot = 1 − (C_ring + C_rot)/2 (§3.3, A.4 Eq.11–12, D.2 Eq.34–38).
   극좌표 LUT (A.6): ρ_k = linspace(ρ_lo, ρ_max, N_r=20), θ_ℓ = 2πℓ/M (M=24), 복소 스펙트럼 bilinear (4 이웃, 가중치 미리 계산)
   → C_m = DFT_θ/M (m≠0) → 대칭 Hann·DFT_t → temporal low-pass (DC ± h_t bin) → E = Σ_c |C̃_m(ρ,ω_t)|²
   → W = g_E·g_obs·E (g_E = σ(f(E/E_max − τ_E)), g_obs = m²/(m²+1), A.6·B.1 w_i = g_i E_i) → Ω* = −ΣWω_t m/ΣWm² (rad/frame)
   → C_rot = Σ band·W/ΣW, band: |ω_t + mΩ*| ≤ Δ (Δ = 1 bin = 2π/T).
   C_ring: frame 별 공간 energy Σ_c|S|² 를 soft 원환 N_r 개 (모서리 sharpness 20) 로 나눈 분포의 entropy H(t) → 1 − mean_t H/log N_r.
   Ω* 부호: 내용이 atan2(행, 열) 이 커지는 쪽으로 돌면 + (행이 아래로 가는 화면에서 시계 방향). synth.sim2_seq(deg>0) 가 + .
   복소 스펙트럼의 위상 기준은 화면 중심 (phase_origin="center"): A.2 의 e^{−imΩt} 식은 공간 원점이 회전 중심이어야 성립.
   DFT 원점 (0,0) 그대로면 고정 위상 e^{−2πi f·c} 가 harmonic 을 섞어 Ω* ≈ 0 (16×32² 3°/frame 에서 −0.23° vs 중심 기준 3.08°).
2. pgml_scale_loss: L_scale = 1 − (C_flow + S_trend)/2 (§3.4, B.6 Lemma B.8–B.9).
   log 반지름 ring 에너지 E_k(t) (ξ_k = linspace(log ρ_lo, log ρ_max, N_ξ=24)) → ∇_ρE·∇_tE 단위장 내적 C_flow,
   centroid ρ_c(t) = Σk E_k/ΣE_k 와 t 의 상관 S_trend. zoom-in 은 ρ_c 가 줄고 zoom-out 은 늚 (기본은 방향 무관 |·|).
3. pgml_motion_loss: L_motion = Σ_i w_i L_i, w = softmax(−L/τ) (τ=0.1, §3.5 Eq.4), 영상별. arm 별 component 는 ARM_COMPONENTS.
논문에 없어 정한 것 (모두 인자):
   - ρ_lo = max(1/H, 1/W): 가장 안쪽 ring 이 DC 에서 1 bin 이상 (DC 제외).
   - band="hard" (기본, PGML review 261117 부터): 논문 Eq.12·37 의 닫힌 구간 1[d ≤ Δ]. "soft" = σ(β(Δ − d)/Δ), β=20 (예전 기본) → Ω* 로도 gradient.
     격자 위 bin (d = Δ 정확히) 은 soft 에서 ½ 로 셈 (정지 영상: Hann 누설 ±1 bin 이 d = Δ 라 soft C_rot ≈ 0.84, hard 1.00).
   - phase_origin="center": 회전 중심 = 화면 중심 ((H−1)/2, (W−1)/2) 으로 위상 기준을 옮김 (위 1. 참고). "corner" = DFT 원점.
   - T < 3 window: C_rot = 0.5 (논문은 scaling proxy 만 0.5 로 정함, rotation 에도 같게), C_ring 은 그대로 계산.
   - scaling ring 은 ring_mode="resample" (A.6 "bilinear polar/log-radius resampling": E_s 를 (e^ξ_k, θ_ℓ) 에서 bilinear 후 θ 평균,
     작은 latent 격자에서 빈 ring 이 없음) × 원환 넓이 ρ_k² (ring_weight="area" 기본 = 원환 energy 합, D.2 Eq.34; "mean" = 예전 밀도 평균). "mask" = Cartesian soft log 원환 (sharpness ring_sharp, ξ 간격 기준).
   - normalize_t=True: E_k(t) 를 t 마다 합 1 로 (논문 "optionally normalized per t"). 밝기·대비 변화가 ∇_tE 로 새지 않게.
   - signed=False: C_flow, S_trend 에 |·| (논문 "direction-agnostic", Lemma B.8 |⟨∇̂_r, ∇̂_t⟩|). True 면 부호 유지
     (zoom-in: S_trend < 0, C_flow > 0).
   - eps_stab = 1e-8 (ring 분포·centroid 분모), ε = 1e-8 (Table 9).
   - u_min = 0 (논문 식 그대로): 관측 가능한 최소 ring 이동 (ring index/frame). > 0 이면 C_flow 분모 Σ|∇_tE|² 에 u_min²Σ|∇_ρE|²,
     S_trend 의 var(ρ_c) 에 u_min²var(t) 를 더함 (A.6 "unmatched branch 는 큰 무의미한 gradient 를 피함" 취지).
     0 이면 ring energy 가 거의 안 변하는 영상 (정지·이동·회전) 에서 단위장·상관의 1/|·| 미분으로 gradient 가 폭주:
     16×32²×4 이동 영상 |∇L_scale| 573 (u_min 0.02 면 13), composite gradient 가 L_trans 의 75배·거의 직교 (2026-11-04 합성).
     0.02 면 2.5%/frame zoom 의 L_scale 변화 ≤ 0.01. 학습에는 0.02 를 권함 (기본값은 논문대로 0).
   - composite detach_weights=False (Eq.4 그대로, w 로도 gradient 가 흐름). True 면 w 를 상수로.
   - contrast_c0 (rotation·scale, 기본 None = 논문 그대로): window L × c²/(c²+c0²) (losses.contrast_gate, detach), translation 과 같은 뜻.
     세 component 모두 정확히 scale 불변이라 대비 c 가 낮으면 gradient 가 1/c 로 커짐 (64² 회전 영상 c = 1…1e-4 에서 |∇L|·c 일정,
     2026-11-04). 상수 영상은 rotation 0.5·scale 1.0 에 gradient 0 이라 translation 의 energy 하한 같은 것은 필요 없음.
   - arm "rot"/"scale" = component 하나짜리 composite (softmax weight 1 → 그 component loss 그대로).
측정 (2026-11-04, synth.sim2_scenario 원판 texture, 16 frame): 논문 고정값 그대로면 L_trans ≈ 0.045–0.14 (Hann 누설 바닥 0.045)
   < L_rot ≥ (1 − C_ring)/2 ≈ 0.38–0.43 (1/f texture 의 C_ring 0.14–0.24) 라 회전·zoom 영상에서도 argmin = trans
   (softmax weight 의 trans 몫 0.75–0.99). 각 component 자체는 맞는 움직임에서 가장 작음. 자세한 표는 tests/test_pgml_full.py.
"""
import math
import warnings
from functools import partial

import torch

from utils_local.physical_aware.b5_losses import _center, _lowpass_slice, _to32, _windows, contrast_gate, pgml_translation_loss

COMPONENTS = ("trans", "rot", "scale")
ARM_COMPONENTS = {"pgml": ("trans", "rot", "scale"), "pgml_wo_trans": ("rot", "scale"), "pgml_wo_rot": ("trans", "scale"),
                  "pgml_wo_scale": ("trans", "rot"), "rot": ("rot",), "scale": ("scale",)}


def _box(x, rho, phase_origin="corner"):
    """x (...,H,W) → (S, ρ, ρ_lo, ρ_max, (h_y, h_x)). S = fftshift(fft2(x)) 의 low-pass 상자 (...,2h_y+1,2h_x+1), DC (h_y,h_x) 는 0.
    fftshift 는 상자 index 만 골라 읽음 (전체 복사 없음). ρ (상자 크기) cycles/sample.
    phase_origin="center": 공간 위상 기준을 화면 중심 ((H−1)/2, (W−1)/2) 으로 (S·e^{2πi f·c}). energy |S|² 는 같음."""
    H, W = x.shape[-2:]
    if min(H, W) < 3:
        raise ValueError(f"H,W={H},{W}: must be at least 3")
    y0, y1 = _lowpass_slice(H, rho)
    x0, x1 = _lowpass_slice(W, rho)
    hy, hx = H // 2 - y0, W // 2 - x0
    ky = torch.arange(-hy, y1 - H // 2, device=x.device)
    kx = torch.arange(-hx, x1 - W // 2, device=x.device)
    S = torch.fft.fft2(x, dim=(-2, -1)).index_select(-2, ky % H).index_select(-1, kx % W)
    fy, fx = ky.to(torch.float64).view(-1, 1) / H, kx.to(torch.float64).view(1, -1) / W
    if phase_origin == "center":
        mask = torch.exp(2j * math.pi * (fy * (H - 1) / 2 + fx * (W - 1) / 2))
    elif phase_origin == "corner":
        mask = torch.ones(len(ky), len(kx), dtype=torch.float64, device=x.device)
    else:
        raise ValueError(f"phase_origin={phase_origin}")
    mask[hy, hx] = 0.0
    rr = torch.sqrt(fy ** 2 + fx ** 2).to(x.dtype)
    rmax = min(hy / H, hx / W)
    return S * mask.to(S.dtype), rr, min(max(1.0 / H, 1.0 / W), rmax), rmax, (hy, hx)


def _polar_lut(hw, H, W, radii, n_angles, device, dtype):
    """상자 (DC = (h_y,h_x)) 에서 (ρ_k, θ_ℓ) 의 bilinear 4 이웃 → (idx (4, K·M) long, w (4, K·M)).
    iy = h_y + ρ sinθ·H, ix = h_x + ρ cosθ·W (A.6 LUT). ρ ≤ ρ_max 라 상자 밖은 안 읽음."""
    hy, hx = hw
    Hb, Wb = 2 * hy + 1, 2 * hx + 1
    th = 2 * math.pi * torch.arange(n_angles, dtype=torch.float64) / n_angles
    r = torch.as_tensor(radii, dtype=torch.float64).view(-1, 1)
    iy = (hy + r * torch.sin(th) * H).reshape(-1)
    ix = (hx + r * torch.cos(th) * W).reshape(-1)
    y0 = iy.floor().clamp(0, Hb - 2)
    x0 = ix.floor().clamp(0, Wb - 2)
    wy, wx = (iy - y0).clamp(0, 1), (ix - x0).clamp(0, 1)
    y0, x0 = y0.long(), x0.long()
    idx = torch.stack([y0 * Wb + x0, y0 * Wb + x0 + 1, (y0 + 1) * Wb + x0, (y0 + 1) * Wb + x0 + 1])
    w = torch.stack([(1 - wy) * (1 - wx), (1 - wy) * wx, wy * (1 - wx), wy * wx])
    return idx.to(device), w.to(device=device, dtype=dtype)


def _sample(Z, idx, w):
    """Z (...,Hb,Wb) (실수·복소) → LUT 점 값 (..., K·M)."""
    return (Z.reshape(*Z.shape[:-2], -1)[..., idx] * w).sum(-2)


def _soft_bands(u, edges, sharp, step):
    """soft 구간 mask (K, ...): M_k = σ(s(u − e_k)/δ) − σ(s(u − e_{k+1})/δ). edges (K+1,)."""
    s = torch.sigmoid(sharp * (u.unsqueeze(0) - edges.view(-1, *([1] * u.dim()))) / step)
    return s[:-1] - s[1:]


def _ring_concentration(Es, rr, rmax, n_rings, sharp, eps_stab):
    """Es (B,T,Hb,Wb) frame 별 공간 energy → C_ring (B,) (D.2 Eq.34). 원환 모서리 r_k = ρ_max·k/N_r, Δr = ρ_max/N_r."""
    edges = torch.linspace(0.0, rmax, n_rings + 1, device=Es.device, dtype=Es.dtype)
    Ek = torch.einsum("bthw,khw->btk", Es, _soft_bands(rr, edges, sharp, rmax / n_rings))
    Ek = Ek / (Ek.sum(-1, keepdim=True) + eps_stab)
    Hr = -(Ek * torch.log(Ek + eps_stab)).sum(-1)
    return 1.0 - Hr.mean(1) / math.log(n_rings)


def _rot_window(x, n_rings, n_angles, rho, ring_sharp, delta_bins, band, band_sharp, tau_E, f, obs_lambda, gate, eps, eps_stab,
                phase_origin):
    """window 하나 → (C_ring, C_rot, Ω*) 각 (B,)."""
    B, C, T, H, W = x.shape
    S, rr, rlo, rmax, hw = _box(x, rho, phase_origin)
    c_ring = _ring_concentration((S.real ** 2 + S.imag ** 2).sum(1), rr, rmax, n_rings, ring_sharp, eps_stab)
    if T < 3:
        return c_ring, torch.full_like(c_ring, 0.5), torch.zeros_like(c_ring)
    idx, w = _polar_lut(hw, H, W, torch.linspace(rlo, rmax, n_rings, dtype=torch.float64), n_angles, x.device, x.dtype)
    Cm = torch.fft.fft(_sample(S, idx, w).view(B, C, T, n_rings, n_angles), dim=-1) / n_angles       # C_m(ρ,t), fftfreq 순서 m
    t0, t1 = _lowpass_slice(T, rho)
    kt = torch.arange(t0 - T // 2, t1 - T // 2, device=x.device)
    hann = torch.hann_window(T, periodic=False, device=x.device, dtype=x.dtype).view(1, 1, T, 1, 1)
    Ct = torch.fft.fft(Cm * hann, dim=2).index_select(2, kt % T)                                         # C̃_m(ρ,ω_t), ω_t 오름차순
    m = torch.fft.fftfreq(n_angles, 1.0 / n_angles).round().to(device=x.device, dtype=x.dtype)
    keep = m != 0
    E = (Ct.real ** 2 + Ct.imag ** 2).sum(1)[..., keep]                                               # (B,Tl,N_r,M−1)
    m = m[keep].view(1, 1, 1, -1)
    wt = (2 * math.pi / T) * kt.to(x.dtype).view(1, -1, 1, 1)
    if gate:
        emax = E.amax(dim=(1, 2, 3), keepdim=True)
        Wt = torch.sigmoid(f * (E / (emax + eps) - tau_E)) * (m * m / (m * m + obs_lambda)) * E
    else:
        Wt = E
    omega = -(Wt * wt * m).sum((1, 2, 3)) / ((Wt * m * m).sum((1, 2, 3)) + eps)
    d = (wt + m * omega.view(-1, 1, 1, 1)).abs()
    delta = delta_bins * 2 * math.pi / T
    if band == "hard":
        bw = (d <= delta).to(x.dtype)
    else:
        bw = torch.sigmoid(band_sharp * (delta - d) / delta)
    c_rot = (bw * Wt).sum((1, 2, 3)) / (Wt.sum((1, 2, 3)) + eps)
    return c_ring, c_rot, omega


def pgml_rotation_loss(V, n_rings=20, n_angles=24, rho=0.3, ring_sharp=20.0, delta_bins=1.0, band="hard", band_sharp=20.0,
                       tau_E=0.1, f=10.0, obs_lambda=1.0, gate=True, eps=1e-8, eps_stab=1e-8, center="mean", window=16,
                       phase_origin="center", contrast_c0=None):
    """→ dict(loss (scalar, 배치 평균), per_video (B,), C_ring, C_rot (B,), Omega (B,) rad/frame detach, n_windows).
    per_video = window 평균 L_rot. gate=False 면 W = E (Eq.11·12 그대로).
    phase_origin="center": 복소 스펙트럼 위상 기준 = 화면 중심 (회전 중심). "corner" = DFT 원점 (0,0) 그대로 (Ω* 가 거의 0 이 됨).
    contrast_c0: None (기본) 이 아니면 window L_rot × c²/(c²+c0²) (모듈 docstring)."""
    if band not in ("soft", "hard"):
        raise ValueError(f"band={band}")
    V = _to32(V)
    wins = _windows(V.shape[2], window)
    rings, rots, oms, gates = [], [], [], []
    with torch.autocast(device_type=V.device.type, enabled=False):
        for s, e in wins:
            x = _center(V[:, :, s:e], center)
            cr, ct, om = _rot_window(x, n_rings, n_angles, rho, ring_sharp, delta_bins, band,
                                     band_sharp, tau_E, f, obs_lambda, gate, eps, eps_stab, phase_origin)
            rings.append(cr)
            rots.append(ct)
            oms.append(om)
            if contrast_c0 is not None:
                gates.append(contrast_gate(x, contrast_c0))
    c_ring, c_rot = torch.stack(rings).mean(0), torch.stack(rots).mean(0)
    if contrast_c0 is None:
        per = 1.0 - 0.5 * (c_ring + c_rot)
    else:
        per = torch.stack([g * (1.0 - 0.5 * (a + b)) for g, a, b in zip(gates, rings, rots)]).mean(0)
    return {"loss": per.mean(), "per_video": per, "C_ring": c_ring, "C_rot": c_rot, "Omega": torch.stack(oms).mean(0).detach(),
            "n_windows": len(wins)}


def _ring_energy(Es, rr, rlo, rmax, hw, H, W, n_xi, n_angles, ring_mode, ring_sharp, ring_weight="area"):
    """Es (B,T,Hb,Wb) → log 반지름 ring energy (B,T,N_ξ), ξ_k = linspace(log ρ_lo, log ρ_max, N_ξ), 그리고 ξ 간격.
    resample: ring k 의 θ 평균 밀도 × (ring_weight "area" 면) 원환 넓이 ∝ ρ_k² (log 간격 원환 넓이 = 2πρ²Δξ) = 원환 energy 합 (§3.4 "ring energy on
    the k-th annulus", D.2 Eq.34 의 Σ_{M_k} E; PGML review 261117 — 예전 기본은 밀도 평균 "mean" 이라 바깥 ring 이 ρ² 만큼 덜 셈). mask 는 원래 합."""
    # 작은 격자 (low-pass 상자가 DC ± 1 bin): log 반지름 구간 0 → mask 는 0 나눔 (NaN) (Codex 261117). resample 은 같은 반지름 ring 들이라 L_scale = 1, gradient 0 (유한)
    if ring_mode == "mask" and not rlo < rmax:
        raise ValueError(f"scale loss: spatial grid {H}x{W} too small for rho (rho_lo {rlo:.4f} >= rho_max {rmax:.4f}); use a larger crop/latent")
    if not rlo < rmax:   # resample: 모든 ring 이 같은 반지름 → scaling 을 못 잼 (L_scale = 1 상수). 학습 격자 (latent 16×28 등) 에서는 안 생김 (Codex r4 261117)
        warnings.warn(f"scale loss: spatial grid {H}x{W} too small for rho (rho_lo {rlo:.4f} >= rho_max {rmax:.4f}) → L_scale is a constant 1", stacklevel=3)
    xi = torch.linspace(math.log(rlo), math.log(rmax), n_xi, dtype=torch.float64)
    step = float(xi[1] - xi[0]) if n_xi > 1 else 1.0
    B, T = Es.shape[:2]
    if ring_mode == "resample":
        idx, w = _polar_lut(hw, H, W, xi.exp(), n_angles, Es.device, Es.dtype)
        dens = _sample(Es, idx, w).view(B, T, n_xi, n_angles).mean(-1)
        if ring_weight == "mean":
            return dens, step
        if ring_weight != "area":
            raise ValueError(f"ring_weight={ring_weight}")
        return dens * (xi.exp() ** 2).to(device=Es.device, dtype=Es.dtype), step
    if ring_mode == "mask":
        edges = torch.cat([xi - step / 2, xi[-1:] + step / 2]).to(device=Es.device, dtype=Es.dtype)
        Mk = _soft_bands(rr.clamp_min(1e-12).log(), edges, ring_sharp, step)
        return torch.einsum("bthw,khw->btk", Es, Mk), step
    raise ValueError(f"ring_mode={ring_mode}")


def _scale_window(x, n_xi, n_angles, rho, ring_mode, ring_sharp, normalize_t, signed, eps, eps_stab, u_min, ring_weight="area"):
    """window 하나 → (C_flow, S_trend, ρ_c 기울기 (ring index/frame), ξ 간격) (B,)."""
    B, C, T, H, W = x.shape
    if T < 3:
        half = x.sum(dim=(1, 2, 3, 4)) * 0 + 0.5   # 입력과 연결된 상수 (backward 가 되게, Codex r3 261117)
        return half, half, torch.zeros_like(half), 1.0
    S, rr, rlo, rmax, hw = _box(x, rho)
    Ek, step = _ring_energy((S.real ** 2 + S.imag ** 2).sum(1), rr, rlo, rmax, hw, H, W, n_xi, n_angles, ring_mode, ring_sharp, ring_weight)
    if normalize_t:
        Ek = Ek / (Ek.sum(-1, keepdim=True) + eps_stab)
    gr = Ek[:, :-1, 1:] - Ek[:, :-1, :-1]                       # ∇_ρE_{k,t} = E_{k+1,t} − E_{k,t} (k ≤ N−2, t ≤ T−2)
    gt = Ek[:, 1:, :-1] - Ek[:, :-1, :-1]                       # ∇_tE_{k,t} = E_{k,t+1} − E_{k,t}
    nr2, nt2 = (gr ** 2).sum((1, 2)), (gt ** 2).sum((1, 2))
    c_flow = (gr * gt).sum((1, 2)) / (torch.sqrt(nr2 + eps) * torch.sqrt(nt2 + eps + u_min ** 2 * nr2))   # Σ ∇̂_ρ·∇̂_t
    k = torch.arange(Ek.shape[-1], device=x.device, dtype=x.dtype)
    rc = (Ek * k).sum(-1) / (Ek.sum(-1) + eps_stab)             # ρ_c(t) (ring index)
    rc = rc - rc.mean(1, keepdim=True)
    tc = torch.arange(T, device=x.device, dtype=x.dtype)
    tc = tc - tc.mean()
    cov, var_t = (rc * tc).mean(1), (tc * tc).mean()
    s_trend = cov / torch.sqrt(((rc * rc).mean(1) + u_min ** 2 * var_t) * var_t + eps)
    if not signed:
        c_flow, s_trend = c_flow.abs(), s_trend.abs()
    return c_flow, s_trend, (cov / var_t).detach(), step


def pgml_scale_loss(V, n_xi=24, n_angles=24, rho=0.3, ring_mode="resample", ring_sharp=20.0, normalize_t=True, signed=False,
                    eps=1e-8, eps_stab=1e-8, center="mean", window=16, u_min=0.0, contrast_c0=None, ring_weight="area"):
    """→ dict(loss (scalar, 배치 평균), per_video (B,), C_flow, S_trend (B,), rho_c_slope (B,) ring index/frame detach,
    alpha (B,) detach, n_windows). alpha = −기울기·Δξ ≈ log 배율/frame (zoom-in +, 진단용: ring 범위 밖으로 드나드는 energy 때문에
    작게 나옴, 32² 2.5%/frame 에서 0.0105 vs 참 0.0247). u_min·contrast_c0 는 모듈 docstring 참고 (기본 0·None = 논문 식)."""
    V = _to32(V)
    wins = _windows(V.shape[2], window)
    flows, trends, slopes, gates, step = [], [], [], [], 1.0
    with torch.autocast(device_type=V.device.type, enabled=False):
        for s, e in wins:
            x = _center(V[:, :, s:e], center)
            cf, st, sl, step = _scale_window(x, n_xi, n_angles, rho, ring_mode, ring_sharp,
                                             normalize_t, signed, eps, eps_stab, u_min, ring_weight)
            flows.append(cf)
            trends.append(st)
            slopes.append(sl)
            if contrast_c0 is not None:
                gates.append(contrast_gate(x, contrast_c0))
    c_flow, s_trend, slope = torch.stack(flows).mean(0), torch.stack(trends).mean(0), torch.stack(slopes).mean(0)
    if contrast_c0 is None:
        per = 1.0 - 0.5 * (c_flow + s_trend)
    else:
        per = torch.stack([g * (1.0 - 0.5 * (a + b)) for g, a, b in zip(gates, flows, trends)]).mean(0)
    return {"loss": per.mean(), "per_video": per, "C_flow": c_flow, "S_trend": s_trend, "rho_c_slope": slope,
            "alpha": -slope * step, "n_windows": len(wins)}


def pgml_motion_loss(V, components=COMPONENTS, tau=0.1, detach_weights=False, trans_kw=None, rot_kw=None, scale_kw=None):
    """composite (§3.5): 영상별 L_i (window 평균) → w = softmax(−L/τ) (있는 component 끼리) → L_motion = Σ w_i L_i.
    → dict(loss (scalar, 배치 평균), per_video (B,), weights {이름: (B,) detach}, L_trans/L_rot/L_scale (B,) detach (있는 것만),
    components, 진단 scalar (detach): v_x, v_y (trans), Omega, C_ring, C_rot (rot), C_flow, S_trend (scale)).
    detach_weights=True 면 w 를 상수로 (값은 같고 gradient 만 다름)."""
    comps = tuple(components)
    if not comps or len(set(comps)) != len(comps) or any(c not in COMPONENTS for c in comps):
        raise ValueError(f"components={components} (allowed: {COMPONENTS})")
    V = _to32(V)
    out, Ls = {}, []
    with torch.autocast(device_type=V.device.type, enabled=False):
        for c in comps:
            if c == "trans":
                r = pgml_translation_loss(V, **dict(trans_kw or {}))
                keys = ("v_x", "v_y")
            elif c == "rot":
                r = pgml_rotation_loss(V, **dict(rot_kw or {}))
                keys = ("Omega", "C_ring", "C_rot")
            else:
                r = pgml_scale_loss(V, **dict(scale_kw or {}))
                keys = ("C_flow", "S_trend")
            out.update({k: r[k].detach().mean() for k in keys})
            out["L_" + c] = r["per_video"].detach()
            Ls.append(r["per_video"])
        L = torch.stack(Ls, 1)                                      # (B, n_comp)
        w = torch.softmax(-L / tau, dim=1)
        if detach_weights:
            w = w.detach()
        per = (w * L).sum(1)
    out.update(loss=per.mean(), per_video=per, weights={c: w[:, i].detach() for i, c in enumerate(comps)}, components=comps)
    return out


LOSSES_FULL = {arm: partial(pgml_motion_loss, components=c) for arm, c in ARM_COMPONENTS.items()}
