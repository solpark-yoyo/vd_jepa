#!/bin/bash
# motion loss LoRA (PGML full · PGML translation · LPMC translation) (B14)
# =====================================================================================================
# Exp: B14 (online) `비교 실험` B9 (B2c) 와 같은 학습 조건 (OpenVid clip 8, 40 step, rank 16, lr 1e-4, batch 1, 256×448×17, seed 0) 에서
#      L_FM 에 주제 A 의 motion loss 를 더한 LoRA arm 세 가지를 학습하고, B2c_vp10 과 같은 10 prompt (seed 42, prompt 당 1) 로 생성해 VideoPhy·VideoPhy-2 로 비교
# 목적: pgml_loss (L_FM + λ·PGML full) · pgml_trans_loss (L_FM + λ·PGML translation) · ours_trans_loss (L_FM + λ·LPMC translation) 가
#       B2c_vp10 의 6 arm (baseline·base·videorepa·aprx_vjs_loss·vjs_rw·vjs_rw_contrastive) 대비 VideoPhy SA·PC 를 어떻게 바꾸는지
# 판정 기준: 표만 (가설 판정 없음). 표 = VideoREPA 논문 표 4 열: VideoPhy SA ↑·PC ↑ (점수 ≥ 0.5 비율 %), VideoPhy-2 SA ↑·PC ↑ (점수 ≥ 4 비율 %). 생성 전 gate: motion 항이 학습 중 줄어야 함 (B14_GATE, 기본 d = 뒤 10% step 의
#           L_motion − 같은 batch 바탕 모델 L_motion 평균 < 0).
# 선행: B2c (B9 clips8 steps40 의 base 학습 conf = workdir/<ckpt>/base/…/seed=0/record/train/conf.json, 학습 latent 폴더), B2c_vp10 6 arm 의 vp10 평가 (표에만)
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/motion_loss_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/ours/motion_loss_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      이 파일 아래 (환경변수로 덮어쓰기)   몸통: shells/others/physical_aware/motion_loss_lora_body.sh (wd_shell 로 찾음)   폴더: shells/others/_paths.sh
# 결과:    arm 마다 workdir/Wan2.2-TI2V-5B-Diffusers/{pgml,pgml_trans,lpmc_trans}/res=256x448x17/clips=8/steps=40/lr=<lr>/rank=16/lam=<λ0>/batch=1/seed=0/
#            {results/vp10_seed42_256x448x17/, eval/physical_aware/{videophy,videophy2}/vp10_seed42_256x448x17/, eval/train/, record/{vp10_seed42_256x448x17,train}/}
#          표 workdir/Wan2.2-TI2V-5B-Diffusers/_tables/physical_aware/videophy/vp10_seed42_256x448x17/B14/main/B14_table.{csv,md},
#          판정·log workdir/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B14/{eval/B14.json, record/log/B14.log}
#          LoRA ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/<loss>/B14/<hp>/seed=0/
# Env:     4090 공용, conda env vd, GPU 단계는 GPU_LOCK (~/tmp/gpu4090.lock) flock. B14_STOP_AFTER=n = 학습 n step 뒤 멈춤 (resume 시험)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-motion loss LoRA (PGML·LPMC)}"; TODO_TITLE="L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건)"
TODO_CRITERION="표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (${B14_GATE:-d})"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"
# B14_* 값: shells/online/physical_aware/_cfg.sh 의 B14 절 (method 별 front-end 와 같이 씀)
# B2c (B9 clips8·steps40, Wan) 의 method 설정 폴더 (ckpt/lora_ckpt/…/B9/<hp> 와 1:1; 2026-11-18 workdir 규칙)
_WM="$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")"; _C=(res=256x448x17 clips=8 steps=40 lr=1e-4 rank=16 batch=1)
_b2c() { case "$1" in
  baseline) wd_method_dir "${_WM}" baseline;;
  base) wd_method_dir "${_WM}" base "${_C[@]}" seed=0;;
  videorepa) wd_method_dir "${_WM}" videorepa "${_C[@]}" teacher=VideoMAEv2 layer=13 ds=1 coef=0.5 margin=0.1 seed=0;;
  aprx_vjs_loss) wd_method_dir "${_WM}" aprx_vjs "${_C[@]}" lam_mode=gradnorm lam=0.1 topk=3 jT=8 js=2 seed=0;;
  vjs_rw|vjs_rw_contrastive) wd_method_dir "${_WM}" "$1" "${_C[@]}" beta=1.0 sign=1 group=all jT=8 js=2 seed=0;;
esac; }
export B14_REF_CONF="${B14_REF_CONF-$(_b2c base)/record/train/conf.json}"   # B2c base arm 학습 입력 (ident.data 비교)
export B14_EXT_ARMS="${B14_EXT_ARMS-$(for a in baseline base videorepa aprx_vjs_loss vjs_rw vjs_rw_contrastive; do printf '%s=%s,' "${a}" "$(_b2c "${a}")"; done | sed 's/,$//')}"
_B="$(wd_shell common/physical_aware/motion_loss_lora_body.sh)" || exit 2
source "${_B}"
