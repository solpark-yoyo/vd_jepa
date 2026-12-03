#!/bin/bash
# CogVideoX-5B aprx_vjs_loss 를 공식 해상도 480×720×49 에서 몇 step 돌려 GPU peak 메모리를 잼 (offline H100 전용; 4090 은 DRY_RUN 만) (B16_memtest)
# =====================================================================================================
# Exp: B16_memtest (offline) 학습 clip 2 개 (b3c_train_clips.csv 앞 2) → cogvideox prep 480×720×49 → lora_train --backbone cogvideox
#      --loss aprx_vjs_loss (V-JEPA 2 rSVD k 8, 16 장 stride 3, λ gradnorm 0.1, 공식 VideoREPA optimizer) 3 step · batch 1 · r 128 a 64.
#      step 마다 train_log.csv 의 peak_vram_mib (torch max_memory_allocated) + 뒤에서 nvidia-smi 1 s 간격 기록 (record/nvidia_smi.csv).
# 목적: cogvideox_vjs_loss_beats_videorepa.sh 의 CogVideoX aprx_vjs_loss arm 이 H100 80 GB 에 들어가는지 (VAE decode VJP 는 tiling 없이 frame batch + gradient checkpointing)
# 판정 기준: "예" = 모든 step 이 끝나고 최대 peak < B16M_LIMIT_MIB (기본 78000); 학습이 OOM 등으로 실패하면 "아니오" (log 에 원인)
# 선행: 없음. ckpt: original_ckpt/ours/CogVideoX-5b, vjepa2-vitl-fpc64-256
# Run:     bash shells/others/check/cogvideox_480p_memtest.sh    Dry-run: DRY_RUN=1 …   (끊기면 같은 명령; resume.pt 에서 이어 함)
# 결과:    (분석 실험 자리, workdir 규칙 2026-11-18) workdir/_analysis/physical_aware/B16_memtest/{eval,record}/<바탕>_aprx_vjs_<H>x<W>x<T>_off<offload>/
#          eval/…/<hp>/B16_memtest.json, record/…/<hp>/{train_log.csv, nvidia_smi.csv, log/B16_memtest.log}, record/…/latents/   LoRA ckpt/lora_ckpt/ours/CogVideoX-5b/aprx_vjs_loss/B16_memtest/<hp>/seed=0/
# Env:     image vd-jepa:h100, GPU 1 장 (GPU_LOCK 을 주면 flock)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
source "${ROOT}/shells/others/_paths.sh"
cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../_exp.sh" || exit 2; DRY_RUN="${DRY_RUN:-0}"; PY="${B_PYTHON:-${PY}}"
env() { command /usr/bin/env "$@"; }
# 1. [Parser]
BASE="${B16M_BASE:-${ROOT}/ckpt/original_ckpt/ours/CogVideoX-5b}"; BASE_NAME="$(basename "${BASE}")"
JM="${MODEL_KEY:-${ROOT}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
CLIPS="${B16M_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
NCLIP="${B16M_CLIPS:-2}"; H="${B16M_H:-480}"; W="${B16M_W:-720}"; T="${B16M_T:-49}"; STEPS="${B16M_STEPS:-3}"
RANK=128; ALPHA=64; LR="${B16M_LR:-1e-4}"; OFFLOAD="${B16M_OFFLOAD:-1}"; K="${B16M_K:-8}"; JSTRIDE="${B16M_JSTRIDE:-3}"
LIMIT_MIB="${B16M_LIMIT_MIB:-78000}"; GPU_LOCK="${GPU_LOCK-}"
(( H % 16 == 0 && W % 16 == 0 && (T - 1) % 8 == 0 )) || { echo "[${TODO_ID}] H·W 16 배수, T = 8N+1 (지금 ${H}×${W}×${T})" >&2; exit 2; }
fsha() { if [[ -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
OUT="$(wd_analysis "${TODO_ID}")" || exit 2; CFG="${BASE_NAME}_aprx_vjs_${H}x${W}x${T}_off${OFFLOAD}"
EVAL_DIR="${OUT}/eval/${CFG}"; RECORD_DIR="${OUT}/record/${CFG}"
DATA="${RECORD_DIR}/latents/cogvideox_${H}x${W}_T=${T}_clips${NCLIP}_csv$(fsha "${CLIPS}" | cut -c1-8)"
HP_TXT="$(printf '%s\n' "loss=aprx_vjs_loss" "backbone=cogvideox" "res=${H}x${W}x${T}" "clips=${NCLIP} $(fsha "${CLIPS}")" "steps=${STEPS}" "r=${RANK} a=${ALPHA} lr=${LR}" \
  "optim=videorepa warmup=100 beta2=0.999" "vjs=gradnorm 0.1 k${K} p2 q1 jT16 js${JSTRIDE} ${JM}" "offload=${OFFLOAD}" "base=${BASE}" "data=${DATA}")"
HP="r${RANK}_a${ALPHA}_steps${STEPS}_clips${NCLIP}_${H}x${W}x${T}_off${OFFLOAD}_t$(printf '%s\n' "${HP_TXT}" | sha256sum | cut -c1-8)"
LORA_DIR="${ROOT}/ckpt/lora_ckpt/ours/${BASE_NAME}/aprx_vjs_loss/${TODO_ID}/${HP}/seed=0"
EVAL_DIR="${EVAL_DIR}/${HP}"; RECORD_DIR="${RECORD_DIR}/${HP}"        # 판정·기록도 설정마다 따로 (Codex optim r1)
LOG="${RECORD_DIR}/log/${TODO_ID}.log"; RES_JSON="${EVAL_DIR}/${TODO_ID}.json"
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null || mkdir -p "${EVAL_DIR}" "${RECORD_DIR}/log"
T0=$(date +%s); SMI_PID=""
finish() {   # finish <예|아니오|실패|중단> <요약>
  [[ -n "${SMI_PID}" ]] && kill "${SMI_PID}" 2> /dev/null
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN: 결과 안 씀"; return 0; }
  "${PY}" -c "import json,sys;a=sys.argv[1:];f=open(a[7],'w',encoding='utf-8');json.dump(dict(todo=a[0],name='CogVideoX aprx_vjs 480×720×49 메모리',verdict=a[1],summary=a[2],limit_mib=int(a[3]),wall_sec=int(a[4]),lora_dir=a[5],time=a[6]),f,ensure_ascii=False);f.write(chr(10));f.close()" \
    "${TODO_ID}" "$1" "$2" "${LIMIT_MIB}" "$(( $(date +%s) - T0 ))" "${LORA_DIR#"${ROOT}"/}" "$(date -u +%FT%TZ)" "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}" \
    || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패" >&2; exit 1; }
  echo "[${TODO_ID}] $1: $2 → ${RES_JSON#"${ROOT}"/}"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "${3:-실패}" "$1"; exit "${2:-1}"; }
run() {
  echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0
  "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$! rc; wait "${pid}"; rc=$?
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" "신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit "${rc}"; fi
  return ${rc}
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
gpu() { if [[ -n "${GPU_LOCK}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}")
echo "[${TODO_ID}] ${BASE_NAME} aprx_vjs_loss ${H}×${W}×${T} clips ${NCLIP} steps ${STEPS} k ${K} offload ${OFFLOAD} limit ${LIMIT_MIB} MiB | lora ${LORA_DIR} | out ${OUT}" | tee -a "${LOG}"
for f in "${BASE}/model_index.json" "${JM}/model.safetensors" "${CLIPS}"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3; done
[[ "${DRY_RUN}" == 1 ]] || printf '%s\n' "${HP_TXT}" > "${RECORD_DIR}/train_settings.txt"
# 2. [Run]
run gpu "${PYE[@]}" -m utils_local.lora_train.cogvideox prep --ckpt "${BASE}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
    --limit "${NCLIP}" --H "${H}" --W "${W}" --T "${T}" --batch_size 1 || die "학습 latent 실패"
if [[ "${DRY_RUN}" != 1 ]] && command -v nvidia-smi > /dev/null; then
  nvidia-smi --query-gpu=timestamp,index,memory.used,memory.total --format=csv,noheader -l 1 >> "${RECORD_DIR}/nvidia_smi.csv" 2> /dev/null & SMI_PID=$!
fi
run gpu "${PYE[@]}" -m utils_local.lora_train.train --backbone cogvideox --loss aprx_vjs_loss --ckpt "${BASE}" --data "${DATA}" --out "${LORA_DIR}" \
    --steps "${STEPS}" --batch_size 1 --lr "${LR}" --rank "${RANK}" --lora_alpha "${ALPHA}" --seed 0 --vjepa "${JM}" --k "${K}" --p 2 --q 1 \
    --jepa_T 16 --jepa_stride "${JSTRIDE}" --lambda_mode gradnorm --lambda0 0.1 --offload_transformer "${OFFLOAD}" --log_dir "${RECORD_DIR}" \
    || die "aprx_vjs_loss 학습 실패 (OOM 이면 log 에 CUDA out of memory)" 1 "아니오"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x x; exit 0; }
[[ -n "${SMI_PID}" ]] && kill "${SMI_PID}" 2> /dev/null; SMI_PID=""
PEAK="$("${PY}" -c "import csv,sys;v=[float(r['peak_vram_mib']) for r in csv.DictReader(open(sys.argv[1],newline='')) if (r.get('peak_vram_mib') or '').strip()];print(int(max(v)) if v else '')" "${RECORD_DIR}/train_log.csv")"   # csv 는 CRLF 로 씀 (Codex 261120 r1)
SMI="$(awk -F, '{gsub(/ MiB/, "", $3); if ($3 + 0 > m) m = $3 + 0} END {print m + 0}' "${RECORD_DIR}/nvidia_smi.csv" 2> /dev/null)"
[[ "${PEAK}" =~ ^[0-9]+$ ]] || die "train_log.csv 에 peak 값이 없음" 1 "판단 불가"
NROW=$(( $(wc -l < "${RECORD_DIR}/train_log.csv") - 1 ))
(( NROW == STEPS )) || die "train_log.csv 의 step 수 ${NROW} ≠ ${STEPS}" 1 "판단 불가"
v="아니오"; (( PEAK < LIMIT_MIB )) && v="예"
finish "${v}" "${STEPS} step 끝; torch peak ${PEAK} MiB, nvidia-smi 최대 ${SMI:-n/a} MiB (한도 ${LIMIT_MIB}); step 시간 $(tail -n +2 "${RECORD_DIR}/train_log.csv" | awk -F, '{printf "%s ", $(NF-1)}')s"
