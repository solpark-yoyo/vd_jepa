#!/bin/bash
# motion loss LoRA (PGML full · PGML translation · LPMC translation) (B14)
# =====================================================================================================
# Exp: B14 (offline) `비교 실험` offline B9 와 같은 학습 조건 (_cfg.sh 의 B9_* 값) 에서 L_FM 에 주제 A 의 motion loss 를 더한 LoRA arm 세 가지를 학습하고,
#      VideoPhy 공식 344 prompt 전체 (seed 42, prompt 당 1) 로 생성해 VideoPhy·VideoPhy-2 로 비교 (B9 offline arm 과 표로 묶으려면 B14_EXT_ARMS)
# 목적: pgml_loss (L_FM + λ·PGML full) · pgml_trans_loss (L_FM + λ·PGML translation) · ours_trans_loss (L_FM + λ·LPMC translation) 가
#       B9 arm (baseline·base·videorepa·…) 대비 VideoPhy SA·PC 를 어떻게 바꾸는지
# 판정 기준: 표만 (가설 판정 없음). 표 = VideoREPA 논문 표 4 열: VideoPhy SA ↑·PC ↑ (점수 ≥ 0.5 비율 %), VideoPhy-2 SA ↑·PC ↑ (점수 ≥ 4 비율 %). 생성 전 gate: motion 항이 학습 중 줄어야 함 (B14_GATE, 기본 d = 뒤 10% step 의
#           L_motion − 같은 batch 바탕 모델 L_motion 평균 < 0).
# 선행: 없음 (학습 latent 는 B9 와 같은 폴더, 없으면 만듦). 표의 다른 arm 은 B14_EXT_ARMS=<code 이름>=<method 설정 폴더>,… (같은 평가 설정으로 읽음)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/motion_loss_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/motion_loss_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      shells/offline/physical_aware/_cfg.sh (B14_*; 평가 = VideoPhy 344 prompt 전체 × seed 42, B14_PROMPT_SET=vp344)   몸통: shells/others/physical_aware/motion_loss_lora_body.sh
# 결과:    arm 마다 workdir/Wan2.2-TI2V-5B-Diffusers/{pgml,pgml_trans,lpmc_trans}/res=…/clips=…/steps=…/lr=…/rank=…/lam=…/batch=…/seed=S/
#            {results,eval/physical_aware/{videophy,videophy2},record}/vp344_seed42_<HxWxT>/ (shells/others/_paths.sh),
#          표 workdir/<ckpt>/_tables/physical_aware/videophy/vp344_seed42_<HxWxT>/B14/main/, 판정·log workdir/<ckpt>/_runs/physical_aware/B14/
#          LoRA ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/<loss>/B14/<hp>/seed=0/
# Env:     image vd-jepa:h100, H100 80GB 1 장. 4090 에서는 DRY_RUN 만
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-motion loss LoRA (PGML·LPMC)}"; TODO_TITLE="L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건)"
TODO_CRITERION="표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (${B14_GATE:-d})"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"
_B="$(wd_shell common/physical_aware/motion_loss_lora_body.sh)" || exit 2
source "${_B}"
