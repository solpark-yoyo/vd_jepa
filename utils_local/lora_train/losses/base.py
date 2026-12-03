"""loss 틀 + `base` (flow matching 만). 모든 arm 이 같은 L_base (실제 clip latent, (seed, step) 으로 정해지는 clip·noise·σ) 를 쓰고,
arm 마다 다른 것은 보조 항 (aux) 하나와 그 계수 λ (fixed 또는 gradnorm = λ0·‖g_base‖/‖g_aux‖), L_base 계수 (base_coef), 표본 가중치뿐이다.

Loss 의 hook (train.py 가 이 순서로 부름, step 마다):
  pre(ctx, b)                   no_grad 준비 (예: aprx_vjs 의 ∂S_k/∂x̂0). 무작위가 필요하면 자기 generator 를 따로 (clip·noise·σ 순서를 안 건드림)
  before_grad_forward(ctx, b)   grad forward 직전 (예: repa 의 block hook 켜기)
  base_weights(ctx, b)          L_base 표본 가중치 [B] 또는 None (= 모두 1)
  aux(ctx, b, v)                → (surrogate 스칼라 tensor — θ gradient 가 그 항의 gradient, log 값 float, 더 남길 dict) 또는 None
train_log.csv 의 열 (모든 arm 같은 꼴): step, clips, sigma, terms, total, base, <aux_name>, lambda, gnorm_base, gnorm_aux, aux_extra, sec, peak_vram_mib."""


class Loss:
    name = "loss"
    aux_name = None          # train_log 의 보조 항 열 이름 (None = 보조 항 없음)
    base_coef = 1.0

    def __init__(self, a):
        self.a = a
        self.lambda_mode = "fixed"
        self.lambda0 = 0.0

    def conf(self):
        """resume·완료 확인에 들어가는 이 loss 의 설정 (다르면 섞지 않고 멈춤)."""
        return {}

    def setup(self, ctx):
        pass

    def extra_params(self):
        return []

    def extra_state(self):
        return {}

    def load_extra_state(self, sd):
        pass

    def pre(self, ctx, b):
        pass

    def before_grad_forward(self, ctx, b):
        pass

    def base_weights(self, ctx, b):
        return None

    def aux(self, ctx, b, v):
        return None

    def lam(self, nb, nv):
        if self.aux_name is None:
            return 0.0
        if self.lambda_mode == "gradnorm":
            return self.lambda0 * nb / nv if nv > 0 else self.lambda0
        return self.lambda0


class BaseLoss(Loss):
    """`base`: L = L_base (flow matching, v* = ε − x0). B9 의 base_lora arm."""
    name = "base"
