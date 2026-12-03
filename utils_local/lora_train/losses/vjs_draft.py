"""`vjs_draft`: L = −S_k(x̂0) 만 (L_base 계수 0, λ 고정 1). B3b (jepa_reward/draft.py, DRaFT K=1) 의 "VJS 를 LoRA 로 직접 역전파" 를
B9 의 같은 data·σ·noise 위에 둔 판: x̂0 은 rollout 마지막 step 이 아니라 실제 clip 의 x_t 에서 한 번 예측한 값.
원래 B3b (생성 rollout 판) 는 jepa_reward/draft.py 그대로 (B5_DRAFT=1). L_base 는 log 에만 (gradient 에는 안 들어감)."""
from utils_local.lora_train.losses.aprx_vjs import AprxVjsLoss


class VjsDraftLoss(AprxVjsLoss):
    name = "vjs_draft"
    base_coef = 0.0

    def __init__(self, a):
        super().__init__(a)
        self.lambda_mode = "fixed"
        self.lambda0 = a.lambda0 if a.lambda0 is not None else 1.0
