#!/bin/bash
# PGML (baseline) · ours (LPMC) motion loss LoRA 파인튜닝에서 loss 가 실제로 줄어드는가 — 고정 probe 로 잰 loss 곡선 (사용자 2026-11-24, loss 미감소 디버깅)
# =====================================================================================================
# 실험 목표: train_log 의 step 별 loss 는 σ·clip 이 무작위라 감소가 안 보임 → 고정 (clip, ε, σ) probe 에서 base·motion loss 를 다시 재서
#           학습이 목적함수를 줄이는지 확인하고, 줄지 않으면 원인을 고친 설정을 찾는다.
# arm:      pgml_loss (PGML full, baseline) · ours_trans_loss (ours LPMC) · pgml_trans_loss (PGML translation 만, 선택)
# 방법:     lora_train.train (Wan2.2-TI2V-5B, 학습 clip 8, 256×448×17) + --probe_n PN --probe_sigmas PS --probe_every PE
#           —> <OUT>/record/probe_log.csv, <OUT>/eval/probe_curve.{png,json}
# 판정 기준 (미리 정함): probe obj (base + λ(σ)·motion) 와 probe motion 이 학습 끝에서 step 0 보다 작고 (rel_change < 0),
#           이웃 probe 점의 감소 비율 (monotone_frac) ≥ 0.8 이면 '감소'.
# 결과:     workdir/_analysis/physical_aware/motion_lora_probe_loss_decreases/<arm>/<TAG>/{results/lora (LoRA·resume.pt), eval/probe_curve.*, record/{train_log.csv,probe_log.csv,log}}
# Run:      GPU=3 bash shells/online/exp_add/motion_lora/motion_lora_probe_loss_decreases.sh     (끊기면 같은 명령 → resume.pt 에서 이어감)
#           값 바꾸기: ARMS="pgml_loss ours_trans_loss" STEPS=40 LR=1e-4 LAM_MODE=sched LAM0=0.1 BATCH=1 TAG=<이름> EXTRA="<train.py 인자>"
# Detach:   DETACH=1 …     Dry-run: DRY_RUN=1 …
# Env:      A6000 48 GB, conda env vd, GPU 하나 (GPU=<번호>)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+$ ]] || { echo "[motion_probe] GPU=<번호 하나> 를 주세요 (예 GPU=3)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh" || exit 2
# 1. [Parser]
ARMS="${ARMS:-pgml_loss ours_trans_loss}"; STEPS="${STEPS:-40}"; LR="${LR:-1e-4}"; RANK="${RANK:-16}"; BATCH="${BATCH:-1}"; SEED="${SEED:-0}"
LAM_MODE="${LAM_MODE:-sched}"; LAM0="${LAM0:-0.1}"; PN="${PN:-8}"; PS="${PS:-0.3,0.5,0.7}"; PE="${PE:-5}"; PB="${PB:-4}"; read -r -a EXTRA_A <<< "${EXTRA:-}"
for x in "${EXTRA_A[@]}"; do case "${x}" in --out|--out=*|--log_dir|--log_dir=*|--stop_after|--stop_after=*) echo "[motion_probe] EXTRA 에 ${x} 는 쓸 수 없음 (결과 자리·완료 판정이 바뀜)" >&2; exit 2;; esac; done
WAN="${WAN:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
DATA="${DATA:-${ROOT}/datasets/physical_aware/aux_latents/wan22_256x448_T=17}"
TAG="${TAG:-steps=${STEPS}_lr=${LR}_lam=${LAM_MODE}${LAM0}_bs=${BATCH}_seed=${SEED}}"
[[ "${TAG}" =~ ^[A-Za-z0-9._=+-]+$ ]] || { echo "[motion_probe] TAG 는 영문·숫자·._=+- 만: ${TAG}" >&2; exit 2; }
BASE_DIR="$(wd_analysis "${TODO_ID}")" || exit 2
for arm in ${ARMS}; do case " pgml_loss pgml_trans_loss ours_trans_loss " in *" ${arm} "*) ;; *) echo "[motion_probe] ARMS 는 pgml_loss · pgml_trans_loss · ours_trans_loss 만: ${arm}" >&2; exit 2;; esac; done
LOGF="${BASE_DIR}/record/log/run_$(date +%y%m%d_%H%M%S).log"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "$(dirname "${LOGF}")"; detach_if_requested "${TODO_ID}" "${LOGF}" "$@"; fi
# 2. [Run]
for arm in ${ARMS}; do
  OUT="${BASE_DIR}/${arm}/${TAG}"
  LAZY=(); [[ "${BATCH}" != 1 && "${LAM_MODE}" == sched ]] && LAZY=(--lazy_data 1)   # motion sched + batch>1 은 lazy_data 경로 (train.py sched_batch_class)
  cmd=("${PY}" -m utils_local.lora_train.train --loss "${arm}" --ckpt "${WAN}" --data "${DATA}" --out "${OUT}/results/lora" --log_dir "${OUT}/record"
       --steps "${STEPS}" --batch_size "${BATCH}" --lr "${LR}" --rank "${RANK}" --seed "${SEED}" --lambda_mode "${LAM_MODE}" --lambda0 "${LAM0}"
       --probe_n "${PN}" --probe_sigmas "${PS}" --probe_every "${PE}" --probe_batch "${PB}" "${LAZY[@]}" "${EXTRA_A[@]}")
  if [[ "${DRY_RUN:-0}" == 1 ]]; then run_cmd "${cmd[@]}"; continue; fi
  mkdir -p "${OUT}/record" "${OUT}/eval" "$(dirname "${LOGF}")"
  echo "[motion_probe] ${arm} → ${OUT}" | tee -a "${LOGF}"
  ( cd "${ROOT}" && "${cmd[@]}" ) 2>&1 | tee -a "${LOGF}" "${OUT}/record/train_stdout.log" || { echo "[motion_probe] ${arm} 실패" | tee -a "${LOGF}"; exit 1; }
  [[ -f "${OUT}/results/lora/lora.safetensors" ]] || { echo "[motion_probe] ${arm}: LoRA 가 끝나지 않음 → 요약을 복사하지 않음" | tee -a "${LOGF}"; exit 1; }
  for f in probe_curve.png probe_curve.json; do [[ -f "${OUT}/record/${f}" ]] && cp -f "${OUT}/record/${f}" "${OUT}/eval/${f}"; done
  [[ -f "${OUT}/eval/probe_curve.json" ]] && echo "[motion_probe] ${arm} probe: $(tr -d '\n ' < "${OUT}/eval/probe_curve.json")" | tee -a "${LOGF}"
done
echo "[Done] motion_lora_probe_loss_decreases → ${BASE_DIR}"
