"""lora_train 바탕 모델 backend (train.py --backbone wan|wan21|cogvideox). 바탕 모델마다 다른 것 (transformer 불러오기, LoRA 형식, 학습 목표·timestep,
x̂0 추정, decode) 만 여기 두고, 학습 loop·resume·log·loss 조합은 train.py 하나가 같게 한다.

backend 인터페이스 (train.py·losses 가 부름):
  name, lora_name (완료 파일 이름), token_px (영상 pixel / token 한 칸; repa teacher 크기)
  check(loss_name, man)          쓸 수 없는 loss·다른 backbone 의 data 면 멈춤
  shift()                        conf 의 "shift" 값 (Wan = flow shift, CogVideoX = None: DDPM 이라 없음)
  conf()                         conf 에 더할 값 (Wan = {} → 옛 conf 와 바이트 단위로 같음)
  load_transformer(ckpt, dev) / inject(tr, rank) / lora_state(tr) / load_lora_state(tr, sd) / save_lora(tr, path, **meta)
  make_batch(data, step, bs, seed, shift) → b (CPU: idx, x0, eps, sig, …)   prepare(b, dev) → b 에 xt·sd·… (device)
  forward(tr, b, c, grad, dev) → 모델 출력 (float)   per_sample(v, b) → [B] L_base   x0hat(b, v)   dx0_dv(b) (x̂0 의 v 미분 계수)
  blocks(tr) (repa hook 대상)   token_grid(xt) → (F, h, w)
WanBackend 의 각 method 는 2026-11-17 전 train.py 의 줄을 그대로 옮긴 것 (같은 연산·같은 순서; pytest 가 옛 결과와 같은지 확인)."""
import math

import torch

from utils_local.jepa_reward import wan

MOTION_LOSSES = ("pgml_loss", "pgml_trans_loss", "ours_trans_loss")


class WanBackend:
    name = "wan"
    lora_name = "lora.safetensors"
    token_px = 32                     # Wan VAE 16 × patch 2

    def __init__(self, a):
        self.a = a

    def check(self, loss_name, man):
        bb = man.get("backbone")
        if bb not in (None, "wan"):
            raise SystemExit(f"[lora_train] --backbone wan 인데 학습 data 가 {bb} 용 (manifest backbone)")
        if getattr(self.a, "lora_alpha", None) is not None:
            raise SystemExit("[lora_train] --lora_alpha 는 cogvideox 만 (Wan LoRA 는 scale 1 고정, 옛 conf 와 같게)")

    def shift(self):
        return self.a.shift or wan.flow_shift(self.a.ckpt)

    def conf(self):
        return self._sched_conf()

    def _sched_conf(self):
        """--lr_sched cosine 일 때만 conf 에 넣음 (const = 옛 conf 그대로; 2026-11-29 PGML 논문 재현)."""
        return {"lr_sched": "cosine"} if getattr(self.a, "lr_sched", "const") == "cosine" else {}

    def load_transformer(self, ckpt, dev):
        return wan.load_transformer(ckpt, dev)

    def inject(self, tr, rank):
        return wan.inject(tr, rank)

    def lora_state(self, tr):
        return wan.lora_state(tr)

    def load_lora_state(self, tr, sd):
        tr.load_state_dict(sd, strict=False)

    def make_optimizer(self, params):
        return torch.optim.AdamW(params, lr=self.a.lr, weight_decay=0.0)        # 옛 train.py 그대로

    def set_lr(self, opt, step):
        """const (기본) = None (옛 판 그대로 LR 상수). cosine = PGML 논문 App. A.8 "cosine LR schedule": lr·½(1 + cos(π·step/steps)), warmup 없음.
        step 의 함수라 resume 에 상태가 없음."""
        if getattr(self.a, "lr_sched", "const") != "cosine":
            return None
        lr = self.a.lr * 0.5 * (1.0 + math.cos(math.pi * step / max(1, self.a.steps)))
        for g in opt.param_groups:
            g["lr"] = lr
        return lr

    def save_lora(self, tr, path, **meta):
        wan.save_lora(tr, path, **meta)

    def make_batch(self, data, step, bs, seed, shift):
        from utils_local.lora_train.train import make_batch
        return make_batch(data, step, bs, seed, shift)

    def prepare(self, b, dev):
        s5 = b["sig"].view(-1, 1, 1, 1, 1)
        b["xt"] = ((1 - s5) * b["x0"] + s5 * b["eps"]).to(dev)
        b["target"] = (b["eps"] - b["x0"]).to(dev)
        b["sd"] = b["sig"].to(dev).view(-1, 1, 1, 1, 1)
        b["ts"] = wan.expand_timestep((b["sig"] * 1000).to(dev), b["xt"])
        return b

    def forward(self, tr, b, c, grad, dev):
        with torch.set_grad_enabled(grad), torch.autocast(dev.type, dtype=torch.bfloat16, enabled=dev.type == "cuda"):
            return tr(hidden_states=b["xt"].to(torch.bfloat16), timestep=b["ts"], encoder_hidden_states=c, return_dict=False)[0].float()

    def per_sample(self, v, b):
        return ((v - b["target"]) ** 2).mean(dim=(1, 2, 3, 4))

    def x0hat(self, b, v):
        return b["xt"] - b["sd"] * v

    def dx0_dv(self, b):
        return -b["sd"]

    def blocks(self, tr):
        return tr.blocks

    def token_grid(self, xt):
        return xt.shape[2], xt.shape[3] // 2, xt.shape[4] // 2


class Wan21Backend(WanBackend):
    """Wan2.1-T2V-1.3B (diffusers 폴더 = utils_local/check/convert_wan21_diffusers.py). Wan2.2-5B 와 다른 점만 둠:
    VAE 8 배 압축 (token 한 칸 = 16 pixel), timestep 은 영상마다 하나 (expand_timesteps 없음), 학습 data 는 1.3B VAE 로 만든 것만."""
    name = "wan21"
    token_px = 16                     # Wan2.1 VAE 8 × patch 2

    def check(self, loss_name, man):
        if man.get("backbone") != "wan21":
            raise SystemExit(f"[lora_train] --backbone wan21 인데 학습 data 의 manifest backbone = {man.get('backbone')!r} (aux_data --backbone wan21 로 만든 data 만)")
        if getattr(self.a, "lora_alpha", None) is not None:
            raise SystemExit("[lora_train] --lora_alpha 는 cogvideox 만")

    def conf(self):
        return {"backbone": "wan21", **self._sched_conf()}

    def prepare(self, b, dev):
        s5 = b["sig"].view(-1, 1, 1, 1, 1)
        b["xt"] = ((1 - s5) * b["x0"] + s5 * b["eps"]).to(dev)
        b["target"] = (b["eps"] - b["x0"]).to(dev)
        b["sd"] = b["sig"].to(dev).view(-1, 1, 1, 1, 1)
        b["ts"] = (b["sig"] * 1000).to(dev)
        return b


def get(name):
    if name == "wan":
        return WanBackend
    if name == "wan21":
        return Wan21Backend
    if name == "cogvideox":
        from utils_local.lora_train.cogvideox import CogVideoXBackend
        return CogVideoXBackend
    raise KeyError(f"backbone {name!r} 없음 (wan, wan21, cogvideox)")
