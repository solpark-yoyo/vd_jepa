#!/bin/bash
# 고정 probe 로 LoRA 학습 전·후 L_FM (와 motion 항) 비교 (B17)
# =====================================================================================================
# Exp: B17 (exp_add) `확인 실험` 학습 log 의 L_FM 은 step 마다 clip·σ·ε 가 달라 앞·뒤를 비교할 수 없음 → 모든 model 에 같은 고정 probe
#      (학습 clip 8 × σ 8 (학습 σ 분포의 분위수) × noise 2 = 128 unit) 를 주고 before (Wan2.2, LoRA 없음) 와 각 LoRA (after) 의 L_FM 을 맞댐
# 목적: B9 (B2c, 40 step·clip 8) 의 Wan LoRA (base·VideoREPA·ours VJS 4 종) 와 B14 motion arm (PGML·PGML-trans·ours (lpmc_trans), 두 설정)
#       이 학습한 loss 를 실제로 줄였는지 (L_FM, motion arm 은 자기 motion 항도)
# 판정 기준: 표만 — arm 마다 probe L_FM ↓ before → after (Δ, %), 낮아진 unit 수; motion arm 은 motion 항 ↓ 도
# 선행: B9 (B2c) LoRA, B14 LoRA (workdir/<ckpt>/{pgml,pgml_trans,lpmc_trans}/**/train_settings.txt 의 lora_dir), 학습 latent 폴더 (wd_latent_dir: 옛 datasets/physical_aware/aux_latents/wan22_256x448_T=17 에 manifest 가 있으면 그것,
#       없으면 workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/latents/wan22_256x448_T=17)
#       utils_local/physical_aware/b17_probe.py 에 research_log/physical_aware/patches_261118/b17_probe.patch 가 들어가 있어야 함 (B18 끝난 뒤 적용)
# Run:     bash shells/online/exp_main/phy_aware/vjs/baselines/lora_keeps_fm_loss_on_probe.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 unit 은 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/baselines/lora_keeps_fm_loss_on_probe.sh   Dry-run: DRY_RUN=1 …
# 값:      이 파일 아래 (환경변수로 덮어쓰기)   몸통: shells/others/physical_aware/fm_probe_body.sh (wd_shell 로 찾음)
# 결과:    workdir/_analysis/physical_aware/B17/{eval,record}/ (2026-11-18 workdir 규칙; 옛 workdir/exp_add/physical_aware/B17_probe/ 를 그대로 옮긴 자리), 표 eval/B17_probe.{csv,md} + B17_probe_table.json + B17_probe_per_sigma.csv,
#          요약 eval/B17_probe.json (finish), unit 원값 record/rows/<model>.jsonl, log record/log/B17_probe.log
# Env:     4090 공용, conda env vd. GPU: 사용자 규칙 "b" (2026-11-18) — GPU_LOCK (~/tmp/gpu4090.lock) flock 안에서 shells/others/check/gpu_yield.sh:
#          남의 GPU process 를 마지막으로 본 지 30 분 (B17_IDLE_MIN, 60 s poll) 뒤 시작; 주제 A·B (vd_pgml·vd_jepa) 의 우리 process 는 flock 순서만.
#          다른 process 는 건드리지 않음. B17_STOP_AFTER_BATCHES=n = 시험용 멈춤
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-고정 probe LoRA 전·후 loss}"
TODO_TITLE="고정 probe (학습 clip 8 × σ 8 × noise 2) 의 L_FM·motion 항: Wan2.2 (LoRA 없음) → 각 LoRA"
TODO_CRITERION="표만: arm 마다 probe L_FM ↓ before → after (Δ, %), motion arm 은 motion 항 ↓ 도"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"         # 결과 = workdir/_analysis/physical_aware/B17/ (fm_probe_body.sh 의 TODO_RUN_DIR)
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)"
export B17_CLIPS="${B17_CLIPS:-8}" B17_SIGMAS="${B17_SIGMAS:-8}" B17_NOISE="${B17_NOISE:-2}" B17_NOISE_BASE="${B17_NOISE_BASE:-17000}"
export B17_BATCH="${B17_BATCH:-8}" B17_RANK="${B17_RANK:-16}"
_WM="$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")"
B17_DATA="${B17_DATA:-$(wd_latent_dir "${_WM}" wan22_256x448_T=17_base)}" || exit 2; export B17_DATA   # 학습 latent = B9 base arm 의 캐시 (probe 는 읽기만)
export B17_B14_RECORD="${B17_B14_RECORD:-$(for m in pgml pgml_trans lpmc_trans; do printf '%s;' "$(dirname "$(wd_method_dir "${_WM}" baseline)")/${m}/**/train_settings.txt"; done | sed 's/;$//')}"   # B14 train_settings.txt glob
export B17_LORA_ROOT="${B17_LORA_ROOT:-${_R}/ckpt/lora_ckpt}" B17_B9_GLOB="${B17_B9_GLOB:-*steps40_clips8*}"
export B17_IDLE_MIN="${B17_IDLE_MIN:-30}" B17_POLL="${B17_POLL:-60}"
export B17_REQUIRE="${B17_REQUIRE:-base,videorepa,aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft,pgml_loss:2,pgml_trans_loss:2,ours_trans_loss:2}"   # <loss>[:최소 개수], 없으면 GPU 전에 멈춤
export B17_STOP_AFTER_BATCHES="${B17_STOP_AFTER_BATCHES:-0}"
_B="$(wd_shell common/physical_aware/fm_probe_body.sh)" || exit 2
source "${_B}"
