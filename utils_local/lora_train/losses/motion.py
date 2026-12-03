"""B14 motion loss arm 세 가지: L = L_base + λ(σ)·L_motion(x̂0). 주제 A (vd_pgml/ori_vd_pgml_0) 의 LoRA 학습과 같은 계산을 이 틀 (train.py) 에 옮긴 것.
  pgml_loss        L_motion = PGML full composite (trans·rot·scale, w = softmax(−L/τ), τ 0.1)
                   = 출처 vd_pgml utils_local/motion_loss/pgml_full.py:pgml_motion_loss (복사본 physical_aware/b14_pgml_full.py)
                     인자는 주제 A train_lora.py:loss_kwargs 의 pgml 기본값 그대로: tau 0.1, detach_weights False, trans_kw {},
                     rot_kw {band: "hard"}, scale_kw {u_min: 0.02 (SCALE_U_MIN), ring_weight: "area"}.
  pgml_trans_loss  L_motion = PGML translation 항만 = 출처 vd_pgml utils_local/motion_loss/losses.py:pgml_translation_loss (기본 인자)
                     (주제 A arm "trans", 복사본 physical_aware/b5_losses.py)
  ours_trans_loss  L_motion = 주제 A 제안 LPMC translation = 출처 losses.py:lpmc_translation_loss (기본 인자; 주제 A arm "lpmc_trans")
PGML 공식 code 는 공개되지 않아 (주제 A third_party 에 없음) 주제 A 의 재구현 (arXiv 2506.02244v2 식) 이 기준.
어디에 거는가 (주제 A train_lora.py:step_losses·motion_loss, --space latent 기본, FINAL_PROPOSAL "Training applies it to the normalized latent x̂0"):
  x̂0 = x_t − σ·v_θ (정규화 latent, decode 없음), V = x̂0.float() (B, 48, T_z, H_z, W_z), fp32·autocast 끔. (256×448×17 → 48×5×16×28)
λ (주제 A train_lora.py:lambda_s): λ(s) = λ0·(1 − s/1000), s = 1000σ → λ = λ0·(1 − σ), λ0 = 0.1 (PGML §4.1, Table 9). --lambda_mode sched (기본).
  sched 는 batch 1 만 (주제 A 도 rank 당 batch 1; batch > 1 이면 멈춤, 2026-11-17 Codex r1). fixed = λ0 그대로, gradnorm = λ0·‖g_base‖/‖g_motion‖ (train.py 공통).
θ gradient: surrogate = L_motion(x̂0(v_θ)) (v 의 graph 를 그대로 탐) → train.py 가 g_motion 을 따로 구해 λ 를 곱해 더함 (주제 A 의 gb + gm 과 같음).
보조 기록 (--motion_ref 1, 기본): 같은 (clip, ε, σ) 에서 LoRA 를 끈 (scale 0 = 바탕 모델) 예측의 L_motion 을 no_grad 로 계산 → aux_extra 의
  ref, d = L_motion − ref (step 1 은 LoRA up 이 0 이라 d = 0). σ·clip 에 따른 L_motion 의 흔들림을 빼고 "학습으로 motion 항이 줄었는가" 를 봄.
  학습 gradient·λ 에는 안 들어감 (기록만)."""
import torch

from utils_local.jepa_reward.wan import LoRALinear
from utils_local.lora_train.losses.base import Loss
from utils_local.physical_aware import b14_pgml_full as P
from utils_local.physical_aware import b5_losses as ML

SCALE_U_MIN = 0.02          # 주제 A train_lora.py SCALE_U_MIN (사용자 결정 2026-11-04)


def pgml_kwargs():
    """주제 A train_lora.py:loss_kwargs (arm pgml, 인자 기본값) 와 같은 값."""
    return {"tau": 0.1, "detach_weights": False, "trans_kw": {}, "rot_kw": {"band": "hard"},
            "scale_kw": {"u_min": SCALE_U_MIN, "ring_weight": "area"}}


def flat(r):
    """loss dict → 기록용 (batch 평균, 주제 A train_lora.py:flat_log 와 같은 열 일부)."""
    keys = ("v_x", "v_y", "valid_frac", "u_mag", "L_trans", "L_rot", "L_scale", "Omega", "C_ring", "C_rot", "C_flow", "S_trend")
    out = {k: float(r[k].detach().float().mean()) for k in keys if k in r and torch.is_tensor(r[k])}
    out.update({"w_" + c: float(w.float().mean()) for c, w in r.get("weights", {}).items()})
    return out


class MotionLoss(Loss):
    aux_name = "motion"
    fn = None               # V → dict(loss, ...)
    src = ""

    def __init__(self, a):
        super().__init__(a)
        self.lambda_mode = a.lambda_mode or "sched"
        self.lambda0 = a.lambda0 if a.lambda0 is not None else 0.1
        if self.lambda_mode == "sched" and getattr(a, "batch_size", 1) != 1:     # Codex r1: batch 안 σ 가 다르면 λ_i·L_i 가 아니게 됨
            raise SystemExit(f"[{self.name}] --lambda_mode sched 는 --batch_size 1 만 (주제 A 도 rank 당 1; 지금 {a.batch_size})")
        self.ref_on = int(getattr(a, "motion_ref", 1))
        self.sig = None
        self.ref = None

    def kwargs(self):
        return {}

    def conf(self):
        return {"lambda_mode": self.lambda_mode, "lambda0": self.lambda0, "motion_space": "latent_x0hat", "motion_src": self.src,
                "motion_kw": self.kwargs(), "base_coef": self.base_coef, "motion_ref": self.ref_on}

    def motion(self, x0hat):
        with torch.autocast(device_type=x0hat.device.type, enabled=False):
            return type(self).fn(x0hat.float(), **self.kwargs())

    def pre(self, ctx, b):
        self.ref = None
        if not self.ref_on:
            return
        tr = ctx["tr"]
        bk = ctx.get("bk")
        tr.eval()
        if bk is not None and bk.name == "cogvideox":              # peft LoRA: adapter 를 끄고 바탕 모델 예측
            with torch.no_grad():
                self.ref = float(self.motion(bk.motion_latent(bk.x0hat(b, bk.base_output(tr, ctx["fwd"]))))["loss"])
            tr.train()
            return
        lora = [m for m in tr.modules() if isinstance(m, LoRALinear)]
        old = [m.scale for m in lora]
        try:
            for m in lora:
                m.scale = 0.0
            with torch.no_grad():
                x0r = b["xt"] - b["sd"] * ctx["fwd"](False)
                self.ref = float(self.motion(x0r)["loss"])
        finally:
            for m, s in zip(lora, old):
                m.scale = s
        tr.train()

    def aux(self, ctx, b, v):
        bk = ctx.get("bk")
        cog = bk is not None and bk.name == "cogvideox"
        x0hat = bk.motion_latent(bk.x0hat(b, v)) if cog else b["xt"] - b["sd"] * v   # 주제 A train_lora.py:x0_from_v (CogVideoX: v-prediction x̂0, [B, C, F, H, W] 로)
        r = self.motion(x0hat)
        sur = r["loss"].float()
        self.sig = bk.noise_level(b) if cog else float(b["sig"].float().mean())
        val = float(sur)
        extra = {k: f"{x:.5g}" for k, x in flat(r).items()}
        if self.ref is not None:
            extra.update(ref=f"{self.ref:.9g}", d=f"{val - self.ref:.9g}")      # gate 가 읽으므로 반올림하지 않음 (Codex r1)
        return sur, val, extra

    def lam(self, nb, nv):
        if self.lambda_mode == "sched":                    # 주제 A lambda_s: λ0·(1 − t/1000), t = 1000σ
            return self.lambda0 * (1.0 - self.sig)
        return super().lam(nb, nv)


class PgmlLoss(MotionLoss):
    name = "pgml_loss"
    src = "vd_pgml/utils_local/motion_loss/pgml_full.py:pgml_motion_loss (components trans,rot,scale)"
    fn = staticmethod(P.LOSSES_FULL["pgml"])

    def kwargs(self):
        return pgml_kwargs()


class PgmlTransLoss(MotionLoss):
    name = "pgml_trans_loss"
    src = "vd_pgml/utils_local/motion_loss/losses.py:pgml_translation_loss"
    fn = staticmethod(ML.pgml_translation_loss)


class OursTransLoss(MotionLoss):
    name = "ours_trans_loss"
    src = "vd_pgml/utils_local/motion_loss/losses.py:lpmc_translation_loss"
    fn = staticmethod(ML.lpmc_translation_loss)


class _PgmlAblation(PgmlLoss):
    """PGML 논문 Table 5·8 의 component ablation (w/o translation·rotation·scaling, 2026-11-29): 남은 component 로만 composite
    (softmax(−L/τ) 가중, 출처 b14_pgml_full.ARM_COMPONENTS). 인자는 pgml_loss 와 같음."""
    arm = ""

    @property
    def src(self):
        return f"vd_pgml/utils_local/motion_loss/pgml_full.py:pgml_motion_loss (components {','.join(P.ARM_COMPONENTS[self.arm])})"



class PgmlWoTransLoss(_PgmlAblation):                # fn 을 class 마다 둠 → probe·motion_gen_eval 의 type(loss).fn 도 같은 함수 (Codex 전 자체 점검)
    name = "pgml_wo_trans"
    arm = "pgml_wo_trans"
    fn = staticmethod(P.LOSSES_FULL["pgml_wo_trans"])


class PgmlWoRotLoss(_PgmlAblation):
    name = "pgml_wo_rot"
    arm = "pgml_wo_rot"
    fn = staticmethod(P.LOSSES_FULL["pgml_wo_rot"])


class PgmlWoScaleLoss(_PgmlAblation):
    name = "pgml_wo_scale"
    arm = "pgml_wo_scale"
    fn = staticmethod(P.LOSSES_FULL["pgml_wo_scale"])
