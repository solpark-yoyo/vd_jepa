#!/bin/bash
# B26 몸통 (online·offline 공통): VJS 저VRAM 근사. lowvram_vjs_matches_full_vjs.sh 가 TODO_*·B26_* 를 정하고 source.
#   B7 의 IntPhys 2 짝 (목록·정확 VJS·정확 시간은 B7 결과를 읽기만, 다시 재지 않음) 에서 arm (lv_<fp32|bf16>_r<해상도>_c<jac chunk>) 마다
#   ① b26_lowvram measure (GPU): 정확 VJS 와 같은 계산 (vjepa2_score.jepa_score) 을 정밀도·입력 해상도·jac chunk 만 바꿔 video 마다 score·시간·peak VRAM
#      (torch.cuda.max_memory_allocated) 을 record/<arm>/{scores.jsonl, timing.csv} 에
#   ② b26_lowvram report (CPU): 짝 방향 일치 (정확 대 arm) ≥ 0.8 이고 peak VRAM·시간 ≤ 0.5 × 정확 → arm 예
#   폴더 (분석 실험, wd_analysis): workdir/_analysis/physical_aware/B26/{results/ (영상 없음), eval/{B26.json, B26_table.{csv,json}},
#     record/{B26_list_<SPLIT>.csv, progress.json, <arm>/{condition.json, scores.jsonl, timing.csv}, stage_times.csv, log/B26.log}}
#   이어 하기: arm 마다 잰 video 는 건너뜀 → 같은 명령. arm 조건 (condition.json) 이 다르면 멈춤.
TODO_LAYOUT=erc
B26_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${B26_SH_DIR}/_todo.sh" || exit 1
source "${B26_SH_DIR}/_stage.sh"
need_ori
# 1. [Parser]
TAG="${SPLIT}_T=${T}_fps=${FPS}"
if [[ -n "${B26_B7_DIR:-}" ]]; then B7D="${B26_B7_DIR}"
elif [[ -d "$(wd_analysis B7)" ]]; then B7D="$(wd_analysis B7)"
else B7D="${ROOT}/workdir/${MODE}/physical_aware/B7"; fi        # 옛 자리 (online B7 은 아직 여기)
[[ "${B7D}" = /* ]] || B7D="${ROOT}/${B7D}"
SRC_LIST="${B7D}/B6_list_${SPLIT}.csv"; EXD="${B7D}/exact/${TAG}"
for f in "${SRC_LIST}" "${EXD}/scores.jsonl" "${EXD}/condition.json" "${EXD}/timing.csv"; do
  [[ -f "${f}" ]] && continue
  [[ "${DRY_RUN}" == 1 ]] && { echo "[B26] DRY_RUN: 선행 B7 결과 없음 (${f}) — 명령 조립만" >&2; continue; }
  die "선행 B7 결과 없음: ${f} (먼저 같은 SPLIT·T·FPS 로 aprx_vjs_matches_full_vjs.sh)" 3
done
IP2="${IP2_ROOT:-${ORI_DIR}/datasets/IntPhys2/${SPLIT}}"; JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -e "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${JM}" 3
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"; ST="${RECORD_DIR}/stage_times.csv"
LIST="${RECORD_DIR}/B26_list_${SPLIT}.csv"
echo "[B26] (${MODE}) SPLIT=${SPLIT} T=${T} FPS=${FPS} arms=${B26_ARMS} batch=${B26_BATCH} | B7 ${B7D#"${ROOT}"/} (읽기만)" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 목록: record/ 에 있으면 B7 목록과 같아야 함 (덮어쓰지 않음), 없으면 tmp → rename 복사
if [[ -f "${LIST}" ]]; then
  [[ "${DRY_RUN}" == 1 ]] || cmp -s "${SRC_LIST}" "${LIST}" || die "record 의 목록 (${LIST#"${ROOT}"/}) 이 B7 목록과 다름 → 멈춤" 3
else
  run cp "${SRC_LIST}" "${LIST}.tmp" && run mv "${LIST}.tmp" "${LIST}" || die "목록 복사 실패"
fi
# 2. [Run]
# GPU 측정 전에 B7 정확의 조건·같은 batch 의 timing 이 있는지 (없으면 다 재도 비교 불가; Codex r1)
REP=(--list "${LIST}" --exact "${EXD}/scores.jsonl" --exact_cond "${EXD}/condition.json" --exact_timing "${EXD}/timing.csv" --record_dir "${RECORD_DIR}" \
     --arms "${B26_ARMS}" --eval_dir "${EVAL_DIR}" --name "${TODO_ID}" --timing_batch "${B26_BATCH}" --T "${T}" --fps "${FPS}" --window center --stride 0 \
     --model_key "${JM}" --data_root "${IP2}")
stage check 0 "${PYC[@]}" -m utils_local.physical_aware.b26_lowvram report "${REP[@]}" --check_only 1 || die "B7 정확의 조건·batch 가 B26 과 다름 (비교 불가)" 3
stage measure 1 timeout --foreground "$(awk -v h="${B26_MAX_HOURS}" 'BEGIN{printf "%d", h*3600}')" "${PYE[@]}" -m utils_local.physical_aware.b26_lowvram measure \
    --data_root "${IP2}" --list "${LIST}" --model_key "${JM}" --record_dir "${RECORD_DIR}" --arms "${B26_ARMS}" --T "${T}" --fps "${FPS}" \
    --window center --batch_size "${B26_BATCH}" --yield_gpu "${YIELD_GPU:-0}"
rc=$?
[[ ${rc} == 124 ]] && { finish "중단" null "시간 상한 B26_MAX_HOURS=${B26_MAX_HOURS} h (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 124; }
[[ ${rc} == 130 || ${rc} == 143 ]] && { finish "중단" null "신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 130; }
[[ ${rc} == 0 ]] || die "측정 실패 rc=${rc} (2 = 조건 다름; 그 밖은 같은 명령으로 이어서)" "${rc}"
stage report 0 "${PYC[@]}" -m utils_local.physical_aware.b26_lowvram report "${REP[@]}" || die "표 실패 (3 = 정확·arm 조건이 다름)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${EVAL_DIR}/${TODO_ID}_table.json"; EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
IFS=$'\t' read -r v msg <<< "$("${PY}" - "${J}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))
print(r["verdict"], " | ".join(f"{k}: {x['verdict']} ({x['reason']})" for k, x in r["arms"].items()), sep="\t")
PY
)"
finish "${v}" "$(cat "${J}")" "${msg}" "${J}" "${EVAL_DIR}/${TODO_ID}_table.csv" "${RECORD_DIR}" "${ST}"
