#!/bin/bash
# VJS-DPO LoRA (B12)
# B12: VJS-DPO LoRA
# =====================================================================================================
# Exp: B12 (online) `LoRA loss 설계` Full VJS 로 고른 같은-prompt 선호 짝 (winner = VJS 최고, loser = 최저) 으로 Flow-DPO LoRA 를 학습해
#      base LoRA·VideoREPA 와 같은 평가 (B2c = B9 전체 비교와 같은 VideoPhy SA·PC, VideoPhy-2, PGML 식 b5 지표, 정확 VJS) 로 비교
# 목적: IDEAS_LATER.md I1. 가설 = vjs_dpo 가 VideoPhy PC 에서 base·VideoREPA 보다 높고 SA 는 낮추지 않음 (PGML 식 지표·u_mag 보정도 함께 봄).
#   arm = baseline (학습 없음) · base (flow matching LoRA) · videorepa (VideoREPA TRD) · vjs_dpo (Flow-DPO, ref = LoRA off, β 5000).
#   짝 data = B11 의 생성 영상 (prompt × seed) · 정확 VJS · u_mag 재사용 (+ 모자라면 extra pool), 평가 prompt 와 겹치는 prompt 는 학습에서 뺌.
#   짝 거르기 (조건 = record/cond.txt): ΔVJS ≥ pool 같은-prompt 짝 |ΔVJS| 의 B12_MARGIN_Q 분위수, B12_UMAG_FILTER=median 이면 |Δu_mag| ≤ 중앙값.
# 판정 기준 (실행 전 미리 정함): 예 = vjs_dpo − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0 이고 부호 검정 p<0.05 (오른 짝 > 내린 짝),
#   SA 원점수 짝 차이 평균 ≥ 0, u_mag 보정 PC 효과 (Δ ~ Δu_mag 회귀 절편) > 0. 아니면 아니오. PC·SA 공통 짝 < 6 이거나 보정 식별 불가면 판단 불가.
#   (계산 = b9_table.verdict 그대로, 판정 arm vjs_dpo). vjs_dpo − videorepa·baseline 짝 비교는 함께 적음 (판정 밖). 학습 짝 < B12_MIN_TRAIN_HARD 면 판단 불가 (exit 6).
# 선행: B11 (조건부) — workdir/_analysis/physical_aware/B11/eval/B11.json 판정 '예' 일 때만 (아니면 exit 5). FORCE=1 은 이 검사를 건너뛰는 code 시험용 (그 결과는 가설 판정에 쓰지 않음; B12.json b11_verdict)
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_dpo_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 짝·step·video 는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_dpo_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 (B12_*; 평가·학습 clip·REPA 값은 _cfg.sh 의 B9_* 를 기본으로)   몸통: shells/others/physical_aware/vjs_dpo_lora_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B12/{eval/{B12.json, B12_table.*, B12_pairs.csv, B12_dpo_pairs*.json}, record/{pairs/, pool/, log/B12.log}, results/pool_extra/,
#          arms/<arm>/{results/<prompt_name>/v<hash>_s<seed>.mp4, record/<prompt_name>/<N>/{gen,vjs,videophy}, eval/physical_aware/<bench>/<N>/, record/train/}}
#          학습 clip latent·짝 cache = workdir/<mode>/exp_main/<바탕>/_data/physical_aware/{latents,pairs}/ (옛 datasets/…/aux_latents 에 manifest 가 있으면 그것)
#          LoRA ckpt/lora_ckpt/ours/<바탕>/{vjs_dpo,base}/B12/<hp>/seed=S/, VideoREPA ckpt/lora_ckpt/baselines/videorepa/<바탕>/B12/<hp>/seed=S/
#          B12_STOP_AFTER=n = 학습 n step 뒤 멈춤 (resume 시험), B12_REUSE 는 새 workdir 규칙에서 쓰지 않음 (모든 arm 을 여기서 돌림)
# Env:     4090 공용, conda env vd, GPU 단계마다 GPU_LOCK flock (~/tmp/gpu4090.lock), measure 는 다른 process 가 오면 양보 (exit 75), nice 10 (_cfg.sh)
#   값 (아래 B12_*): 평가·생성·VJS·REPA 는 B9 online (_cfg.sh B9 절) 과 같게 (B9 재사용 조건), 학습 steps 40 · batch 1 · rank 16 · lr 1e-4 · seed 0 (세 학습 arm 같음),
#   β 5000 (Diffusion-DPO 기본), 짝 margin_q 0.5 · u_mag median · 최소 12 (모자라면 extra pool videophy.txt 8 prompt × B11 seed 4), 판정 짝 ≥ 6.
#   시간 추정 (B5·B9·B11 online 실측: 생성 ≈ 10 s/video + load 2 분, 정확 VJS T=8 ≈ 58.6 s/video, VideoPhy ≈ 5 s/video/bench, LoRA step ≈ 2.5 s, DPO step ≈ 4 fwd):
#   extra pool 32 video ≈ 생성 8 분 + VJS 31 분 + u_mag 2 분; 학습 3 arm ≈ 15 분; 평가 4 arm × 8 video ≈ 생성 15 + VideoPhy 12 + VJS 31 + 지표 4 분 → GPU ≈ 2 h.
#   (B11 pool 로 짝이 충분하거나 baseline 을 B9 에서 가져오면 더 짧음)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS-DPO LoRA}"; TODO_TITLE="Full VJS 선호 짝 Flow-DPO LoRA 대 base·VideoREPA (VideoPhy·VideoPhy-2·PGML 식·정확 VJS)"
TODO_CRITERION="예 = vjs_dpo − base 의 VideoPhy PC 원점수 짝 차이 평균 > 0 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 보정 PC 효과 > 0 (PC·SA 공통 짝 < 6 또는 보정 식별 불가면 판단 불가); 선행 B11 '예'"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
export B12_ARMS="${B12_ARMS:-baseline,base,videorepa,vjs_dpo}" B12_REUSE="${B12_REUSE:-1}" B12_MIN_PAIRS="${B12_MIN_PAIRS:-6}"
export B12_STEPS="${B12_STEPS:-40}" B12_BATCH="${B12_BATCH:-1}" B12_RANK="${B12_RANK:-16}" B12_LR="${B12_LR:-1e-4}" B12_SEED="${B12_SEED:-0}" B12_DPO_BETA="${B12_DPO_BETA:-5000}"
export B12_VJS_SIGN="${B12_VJS_SIGN:-1}" B12_MARGIN_Q="${B12_MARGIN_Q:-0.5}" B12_UMAG_FILTER="${B12_UMAG_FILTER:-median}"
export B12_MIN_TRAIN_PAIRS="${B12_MIN_TRAIN_PAIRS:-12}" B12_MIN_TRAIN_HARD="${B12_MIN_TRAIN_HARD:-4}" B12_EXTRA_N="${B12_EXTRA_N:-8}" B12_EXTRA_GEN_BATCH="${B12_EXTRA_GEN_BATCH:-2}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh" || exit 2   # baseline_dir (공식 repo 자리)
export B12_EXTRA_SRC="${B12_EXTRA_SRC:-$(baseline_dir VideoREPA evaluation/videophy/videophy.txt)}"
export B12_CLIPS="${B12_CLIPS-${B9_CLIPS}}" B12_H="${B12_H:-${B9_H}}" B12_W="${B12_W:-${B9_W}}" B12_T="${B12_T:-${B9_T}}"
export B12_REPA_TEACHER="${B12_REPA_TEACHER:-${B9_REPA_TEACHER}}" B12_REPA_LAYER="${B12_REPA_LAYER:-${B9_REPA_LAYER}}" B12_REPA_DS="${B12_REPA_DS:-${B9_REPA_DS}}"
export B12_REPA_COEF="${B12_REPA_COEF:-${B9_REPA_COEF}}" B12_REPA_MARGIN="${B12_REPA_MARGIN:-${B9_REPA_MARGIN}}"
export B12_EVAL_LIMIT="${B12_EVAL_LIMIT-${B9_EVAL_LIMIT}}" B12_EVAL_SEEDS="${B12_EVAL_SEEDS:-${B9_EVAL_SEEDS}}" B12_EVAL_SEED0="${B12_EVAL_SEED0:-${B9_EVAL_SEED0}}"
export B12_GEN_H="${B12_GEN_H:-${B9_GEN_H}}" B12_GEN_W="${B12_GEN_W:-${B9_GEN_W}}" B12_GEN_T="${B12_GEN_T:-${B9_GEN_T}}" B12_NFE="${B12_NFE:-${B9_NFE}}"
export B12_GEN_BATCH="${B12_GEN_BATCH:-${B9_GEN_BATCH}}" B12_VP_BATCH="${B12_VP_BATCH:-${B9_VP_BATCH}}" B12_VP2="${B12_VP2:-${B9_VP2}}"
export B12_JT="${B12_JT:-${B9_JT}}" B12_JSTRIDE="${B12_JSTRIDE:-${B9_JSTRIDE}}" B12_JBATCH="${B12_JBATCH:-${B9_JBATCH}}"
export B12_CLIP_MODEL="${B12_CLIP_MODEL-${B9_CLIP_MODEL}}" B12_MET_BATCH="${B12_MET_BATCH:-${B9_MET_BATCH}}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_dpo_lora_body.sh)" || exit 2
