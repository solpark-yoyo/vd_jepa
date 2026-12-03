"""B9: LoRA loss 비교 trainer (Wan2.2-TI2V-5B). 같은 실제 clip latent·step·seed 위에서 loss 만 바꿔 LoRA 를 학습한다.

  train.py      --loss {base, aprx_vjs_loss, repa, vjs_rw, vjs_draft} (registry: losses/__init__.py)
  losses/       base (flow matching 만), aprx_vjs (L_base + λ·(−S_k), B3c 와 같은 계산), repa (VideoREPA TRD, VideoREPA @ 8d581dc 에서 옮김),
                vjs_rw (reward 가중), vjs_draft (−S_k 만)
data 는 jepa_reward/aux_data.py 의 clip latent (datasets/physical_aware/aux_latents/…), LoRA 형식은 jepa_reward/wan.py (gen.py --lora 로 바로 생성).
"""
