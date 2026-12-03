"""`vjs_dpo`: Flow-DPO loss on preference pairs (winner w, loser l) chosen by Full VJS (B12).

출처 (식·β):
  Diffusion-DPO — Wallace et al., "Diffusion Model Alignment Using Direct Preference Optimization", CVPR 2024 (arXiv 2311.12908);
    공식 code SalesforceAIResearch/DiffusionDPO train.py: model_losses = mean((pred − target)²) (sample 마다), model_diff = L_w − L_l,
    ref_diff = (ref model 로 같은 값), inside = −0.5·beta_dpo·(model_diff − ref_diff), loss = −logsigmoid(inside).mean(),
    w·l 은 같은 noise·같은 timestep (noise.chunk(2)[0].repeat), 기본 --beta_dpo 5000 (SD1.5·SDXL 예제 값).
  Flow-DPO — Liu et al., "Improving Video Generation with Human Feedback", 2025 (arXiv 2501.13918): 같은 꼴을 rectified flow 의
    velocity 오차 ‖v_θ(x_t, t) − (ε − x0)‖² 로 (β 상수).
여기 식 (위와 같음): e(x) = mean_{C,F,H,W} (v(x_t) − (ε − x0))², x_t = (1−σ)x0 + σε, w·l 이 같은 σ·ε (pair 마다),
  L = −log σ( −β/2 · [ (e_θ(w) − e_ref(w)) − (e_θ(l) − e_ref(l)) ] ),  ref = 같은 transformer 에서 LoRA 를 끈 것 (scale 0, no_grad).
  β 기본 5000 (Diffusion-DPO 공식 기본값). L_base 계수 0 (Diffusion-DPO 와 같이 DPO 항만).
pair data 는 train.py 의 단일 clip batch 와 꼴이 달라 pair 학습기 (utils_local/physical_aware/b12_train.py) 가 이 class 의 pair_step 을 부른다.
  train.py --loss vjs_dpo 로 부르면 setup 에서 멈춤 (pair 없이 돌지 않게)."""
import contextlib
import math

import torch
import torch.nn.functional as F

from utils_local.lora_train.losses.base import Loss

BETA_DEFAULT = 5000.0          # Diffusion-DPO 공식 train.py --beta_dpo 기본값


def flow_err(v, target):
    """sample 마다 평균 제곱 오차 [B] (Diffusion-DPO 의 mean(dim=[1,2,3]) 와 같은 꼴; 여기는 C,F,H,W)."""
    return ((v.float() - target.float()) ** 2).mean(dim=tuple(range(1, v.dim())))


def dpo_terms(err_w, err_l, ref_w, ref_l, beta):
    """→ (loss 스칼라, 통계 dict). err_* = θ 오차 [B] (grad), ref_* = ref 오차 [B] (no grad)."""
    model_diff = err_w - err_l
    ref_diff = (ref_w - ref_l).detach()
    inside = -0.5 * beta * (model_diff - ref_diff)
    loss = -F.logsigmoid(inside).mean()
    st = {"implicit_acc": float((inside > 0).float().mean()), "inside": float(inside.detach().mean()),
          "model_diff": float(model_diff.detach().mean()), "ref_diff": float(ref_diff.mean())}
    return loss, st


def lora_modules(model):
    from utils_local.jepa_reward.wan import LoRALinear
    return [m for m in model.modules() if isinstance(m, LoRALinear)]


@contextlib.contextmanager
def lora_off(model):
    """LoRA 덧셈을 끈 원 모델 (ref). scale 을 0 으로 두었다가 되돌림 (예외에도)."""
    mods = lora_modules(model)
    if not mods:
        raise RuntimeError("[vjs_dpo] LoRA layer 가 없음 (ref = LoRA off 를 만들 수 없음)")
    old = [m.scale for m in mods]
    try:
        for m in mods:
            m.scale = 0.0
        yield len(mods)
    finally:
        for m, s in zip(mods, old):
            m.scale = s


class VjsDpoLoss(Loss):
    name = "vjs_dpo"
    aux_name = "dpo"
    base_coef = 0.0
    pair = True

    def __init__(self, a):
        super().__init__(a)
        b = getattr(a, "dpo_beta", None)
        self.beta = float(BETA_DEFAULT if b is None else b)
        if not (math.isfinite(self.beta) and self.beta > 0):
            raise SystemExit(f"[vjs_dpo] β 는 양수여야 함: {self.beta}")
        self.lambda_mode, self.lambda0 = "fixed", 1.0

    def conf(self):
        return {"dpo_beta": self.beta, "ref": "lora_off", "err": "mean_CFHW((v-(eps-x0))^2)", "pair_noise": "shared_eps_sigma", "base_coef": 0.0}

    def setup(self, ctx):
        if "pairs" not in ctx:
            raise SystemExit("[vjs_dpo] pair data 가 필요: utils_local.physical_aware.b12_train 으로 학습 (train.py 의 단일 clip batch 로는 안 됨)")

    def pair_step(self, fwd, tr, xw, xl, eps, sig, c):
        """fwd(xt [N,...], sig [N], c [N,...], grad) → v. xw·xl [B,...] (같은 prompt 짝), eps [B,...], sig [B], c [B,...].
        → (loss, θ raw 오차 평균 float, 통계 dict). w·l 을 한 batch [2B] 로 (같은 ε·σ)."""
        x0 = torch.cat([xw, xl]); e = torch.cat([eps, eps]); s = torch.cat([sig, sig]); cc = torch.cat([c, c])
        s5 = s.view(-1, *([1] * (x0.dim() - 1)))
        xt = (1 - s5) * x0 + s5 * e
        target = e - x0
        B = xw.shape[0]
        with torch.no_grad(), lora_off(tr):
            ref = flow_err(fwd(xt, s, cc, False), target)
        err = flow_err(fwd(xt, s, cc, True), target)
        loss, st = dpo_terms(err[:B], err[B:], ref[:B], ref[B:], self.beta)
        st["ref_err"] = float(ref.mean())
        return loss, float(err.detach().mean()), st
