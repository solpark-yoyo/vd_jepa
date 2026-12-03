#!/bin/bash
# PGML (baseline) · ours (LPMC) motion loss LoRA 가 생성 영상의 motion loss 를 실제로 낮추는가, 그리고 motion loss 가 full VJS 와 상관이 있는가 (사용자 2026-11-24)
# =====================================================================================================
# 실험 목표: probe (학습 latent) 에서 줄어든 motion loss 가 새 prompt 의 생성 영상에서도 줄어드는지, 그 값이 full VJS 와 같이 움직이는지.
# arm:      base (LoRA 없음) · fm_only (λ=0 대조) · pgml_orig (λ0 0.1) · pgml_fix (λ0 3 lr 5e-5 80 step) · lpmc_orig · lpmc_fix
#           (LoRA 는 motion_lora_probe_loss_decreases.sh 의 결과; ARMS="<이름>=<lora.safetensors|none> …" 로 바꿈)
# 방법:     vp10 prompt × N_SEEDS seed (seed 42..; arm 끼리 같은 noise) Wan2.2-TI2V-5B 256×448×17 NFE 20 생성 (jepa_reward.gen)
#           —> 생성 latent 에 학습과 같은 pgml·pgml_trans·lpmc (physical_aware.motion_gen_eval losses)
#           —> full VJS (jepa_score.measure, T 8 stride 2 window center) —> 표·상관 (motion_gen_eval table)
# 판정 기준 (미리 정함): 'motion loss 가 낮아짐' = fix arm 의 그 loss 가 base·fm_only 둘 다보다 낮고 짝 검정 p < 0.05
#           (prompt 단위 짝 차이의 부호 뒤집기 순열 검정, CI = prompt cluster bootstrap).
#           '상관 있음' = 모든 영상을 합친 Spearman ρ 의 prompt 안 순열 p < 0.05 (prompt 단위·prompt 안 상관도 같이 적음) (부호도 적음; motion 은 낮을수록, VJS 는 높을수록 좋음 → 기대는 ρ < 0).
# 결과:     workdir/_analysis/physical_aware/motion_lora_lowers_gen_motion_loss/{results/<arm>/ (영상·latent·list.csv),
#           record/<arm>/{motion_losses.jsonl, vjs/}, record/log/, eval/motion_vs_vjs.{json,csv,png}, eval/motion_vs_vjs_videos.csv}
# 선행:     shells/online/exp_add/motion_lora/motion_lora_probe_loss_decreases.sh (LoRA)
# Run:      GPU=3 bash shells/online/exp_add/motion_lora/motion_lora_lowers_gen_motion_loss.sh   (끊기면 같은 명령; 끝난 영상·값은 건너뜀)
#           값 바꾸기: N_SEEDS=4 SEED0=42 NFE=20 GEN_BATCH=2 JBATCH=2 ARMS="…"
# Detach:   DETACH=1 …     Dry-run: DRY_RUN=1 …
# Env:      A6000 48 GB, conda env vd, GPU 하나 (GPU=<번호>)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+$ ]] || { echo "[motion_gen] GPU=<번호 하나> 를 주세요 (예 GPU=3)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh" || exit 2
# 1. [Parser]
LD="${ROOT}/workdir/_analysis/physical_aware/motion_lora_probe_loss_decreases"
lo() { echo "${LD}/$1/$2/results/lora/lora.safetensors"; }
ARMS="${ARMS:-base=none fm_only=$(lo ours_trans_loss steps=80_lr=5e-5_lam=fixed0_bs=1_seed=0) \
pgml_orig=$(lo pgml_loss steps=40_lr=1e-4_lam=sched0.1_bs=1_seed=0) pgml_fix=$(lo pgml_loss steps=80_lr=5e-5_lam=sched3_bs=1_seed=0) \
lpmc_orig=$(lo ours_trans_loss steps=40_lr=1e-4_lam=sched0.1_bs=1_seed=0) lpmc_fix=$(lo ours_trans_loss steps=80_lr=5e-5_lam=sched3_bs=1_seed=0)}"
N_SEEDS="${N_SEEDS:-4}"; SEED0="${SEED0:-42}"; NFE="${NFE:-20}"; GEN_BATCH="${GEN_BATCH:-2}"; JBATCH="${JBATCH:-2}"
PROMPTS="${PROMPTS:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}"
WAN="${WAN:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"; JM="${JM:-${ROOT}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
BASE_DIR="$(wd_analysis "${TODO_ID}")" || exit 2
LOGF="${BASE_DIR}/record/log/run_$(date +%y%m%d_%H%M%S).log"
ARMS_ABS=""
for x in ${ARMS}; do
  n="${x%%=*}"; l="${x#*=}"; [[ "${l}" == none ]] || l="$(realpath -m -- "${l}")"   # 호출 폴더 기준 → 절대 경로 (실행은 ROOT 에서; Codex r2)
  ARMS_ABS+=" ${n}=${l}"
  [[ "${l}" =~ ^[A-Za-z0-9_./=+-]+$ ]] || { echo "[motion_gen] LoRA 경로에 공백·특수 문자: ${l}" >&2; exit 2; }
  [[ "${n}" =~ ^[A-Za-z0-9_]+$ ]] || { echo "[motion_gen] arm 이름은 영문·숫자·_ 만: ${n}" >&2; exit 2; }
  [[ "${l}" == none || -f "${l}" || "${DRY_RUN:-0}" == 1 ]] || { echo "[motion_gen] ${n}: LoRA 없음 ${l} (선행 shell 먼저)" >&2; exit 3; }
done
ARMS="${ARMS_ABS# }"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "$(dirname "${LOGF}")"; detach_if_requested "${TODO_ID}" "${LOGF}" "$@"; fi
r() { if [[ "${DRY_RUN:-0}" == 1 ]]; then run_cmd "$@"; else echo "+ $*" >> "${LOGF}"; ( cd "${ROOT}" && "$@" ) 2>&1 | tee -a "${LOGF}"; fi; }
[[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$(dirname "${LOGF}")"
# 2. [Run]
TARGS=()
for x in ${ARMS}; do
  n="${x%%=*}"; l="${x#*=}"; G="${BASE_DIR}/results/${n}"; R="${BASE_DIR}/record/${n}"
  LA=(); [[ "${l}" != none ]] && LA=(--lora "${l}")
  # gen.py 의 seed = SEED0 + k (prompt 마다 같은 seed 목록 → arm 끼리 같은 noise)
  r "${PY}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS}" --out "${G}" --n_seeds "${N_SEEDS}" --seed0 "${SEED0}" --H 256 --W 448 --T 17 \
     --nfe "${NFE}" --batch_size "${GEN_BATCH}" "${LA[@]}" || { echo "[motion_gen] ${n} 생성 실패 (같은 명령으로 이어서)" | tee -a "${LOGF}"; exit 1; }
  r "${PY}" -m utils_local.physical_aware.motion_gen_eval losses --gen_dir "${G}" --out "${R}/motion_losses.jsonl" || { echo "[motion_gen] ${n} motion loss 실패" | tee -a "${LOGF}"; exit 1; }
  r "${PY}" -m utils_local.jepa_score.measure --model_key "${JM}" --T 8 --stride 2 --window center --batch_size "${JBATCH}" --yield_gpu 0 \
     --data_root "${G}" --list "${G}/list.csv" --out "${R}/vjs" || { echo "[motion_gen] ${n} full VJS 실패 (같은 명령으로 이어서)" | tee -a "${LOGF}"; exit 1; }
  TARGS+=(--arm "${n}=${G},${R}/motion_losses.jsonl,${R}/vjs")
done
r "${PY}" -m utils_local.physical_aware.motion_gen_eval table "${TARGS[@]}" --base base,fm_only --out_dir "${BASE_DIR}/eval" || { echo "[motion_gen] 표 실패" | tee -a "${LOGF}"; exit 1; }
echo "[Done] motion_lora_lowers_gen_motion_loss → ${BASE_DIR}/eval/motion_vs_vjs.json"; [[ "${DRY_RUN:-0}" == 1 ]] || echo "[Done]" >> "${LOGF}"
