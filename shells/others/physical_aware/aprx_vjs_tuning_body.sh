#!/bin/bash
# B10 몸통 (online·offline 공통): 근사 VJS 개선. tuned_aprx_vjs_matches_full_vjs.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION·B10_* 를 정하고 source.
#   범위 (사용자 지정 2026-11-17): js_gd 근사 (rSVD top-k; past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py compute_jepa_gradient) 만.
#   arm = k·p·q·eps_fd 조합 (B10_ARMS, 앞부터 우선순위), 계산은 b6_approx.rsvd_topk_score (B6·B7 과 같은 code, 바꾸지 않음).
#   ① B7 의 목록을 record/ 에 복사 (B7 은 읽기만) ② arm 마다 근사 score (b10_approx; GPU, GPU_LOCK flock, timeout B10_MAX_HOURS)
#   ③ b10_report (CPU): B7 정확 VJS·σ 와 맞대 B7 기준 (a)(b)(c) + scene 정규화 (사후) + 정확 top-k 기준선 표 (rSVD 가 완벽할 때의 값) + B7 근사 k=3 (다시 안 잼)
#   폴더 (path 규칙): workdir/<MODE>/physical_aware/B10/{results/ (이 TODO 는 영상 없음), eval/{B10.json, B10_table.*, B10_oracle_topk.*,
#     B10*.png}, record/{B10_list_<SPLIT>.csv, progress.json, args.json, <arm>/{scores.jsonl, timing.csv, grad_timing.csv, condition.json}, log/B10.log}}
#   이어 하기: arm 마다 scores.jsonl·grad_timing.csv 에 있는 video 는 건너뜀 → 끊기면 같은 명령. kill·Ctrl-C·시간 상한 = '중단'.
TODO_LAYOUT=erc
B10_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || { echo "Error: aprx_vjs_tuning_body.sh 자리를 못 찾음" >&2; exit 1; }   # _todo.sh 가 cd ROOT 하기 전에 절대 경로로
source "${B10_SH_DIR}/_todo.sh" || exit 1
source "${B10_SH_DIR}/_paths.sh" || exit 1
# 1. [Parser]
B10_ARMS="${B10_ARMS:-js_k3_p2_q2_fd1e-4,js_k9_p2_q2_fd1e-4,js_k3_p2_q4_fd1e-4,js_k16_p2_q2_fd1e-4,js_k32_p2_q2_fd1e-4,js_k64_p2_q2_fd1e-4}"
B10_BATCH="${B10_BATCH:-2}"; B10_SEED="${B10_SEED:-0}"; B10_GRAD_N="${B10_GRAD_N:-0}"; B10_MAX_HOURS="${B10_MAX_HOURS:-1.2}"
B10_B7_KS="${B10_B7_KS:-3}"
TAG="${SPLIT}_T=${T}_fps=${FPS}"
B7D="${B10_B7_DIR:-${RES_ROOT}/B7}"; [[ "${B7D}" = /* ]] || B7D="${ROOT}/${B7D}"
SRC_LIST="${B7D}/B6_list_${SPLIT}.csv"; EXD="${B7D}/exact/${TAG}"; B7A="${B7D}/B6_approx/${TAG}"
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"
LIST="${RECORD_DIR}/B10_list_${SPLIT}.csv"
for f in "${SRC_LIST}" "${EXD}/scores.jsonl"; do
  if [[ ! -f "${f}" ]]; then
    [[ "${DRY_RUN}" == 1 ]] && { echo "[B10] DRY_RUN: 선행 B7 결과 없음 (${f}) — 명령 조립만 계속" >&2; continue; }
    die "선행 B7 결과 없음: ${f} (먼저 bash ${SELF}/aprx_vjs_matches_full_vjs.sh, 같은 SPLIT·T·FPS)" 3
  fi
done
[[ -f "${IP2}/metadata.csv" || "${DRY_RUN}" == 1 ]] || die "IntPhys 2 없음: ${IP2}/metadata.csv" 3
[[ -n "${MODEL_KEY:-}" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음 (MODEL_KEY=…)" 3
echo "[B10] (${MODE}) SPLIT=${SPLIT} T=${T} FPS=${FPS} arms=${B10_ARMS} batch=${B10_BATCH} seed=${B10_SEED} grad_n=${B10_GRAD_N} \
B10_MAX_HOURS=${B10_MAX_HOURS} | B7 ${B7D#"${ROOT}"/} (읽기만, 근사 참고 k=${B10_B7_KS})" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
# python 은 utils_local/**/__pycache__·사용자 matplotlib cache 에 쓰지 않음 (cache 는 record/ 아래)
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 MPLCONFIGDIR="${RECORD_DIR}/.mplconfig" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1)
# 2. [Run]
# B7 의 정확·근사가 지금 조건으로 잰 것인지 먼저 확인 (다르면 exit 3, 비교 안 함): 정확 condition.json 전체 (measure.condition_of),
#   args.json 의 checkpoint 경로·data_root (실제 경로), 목록 id (순서까지), B7 근사의 model·T·fps·stride·window·전처리
run "${PYE[@]}" "${PY}" -m utils_local.physical_aware.b10_report --check_only 1 --exact "${EXD}/scores.jsonl" --b7_approx_dir "${B7A}" \
    --list "${SRC_LIST}" --data_root "${IP2}" --model_key "${MODEL_KEY:-?}" --T "${T}" --fps "${FPS}" --window center \
    || die "B7 측정 조건이 지금 조건과 다름 (B10_B7_DIR·MODEL_KEY·IP2_ROOT·T·FPS 확인)" 3
# 목록: record/ 에 이미 있으면 B7 목록과 같아야 함 (다르면 덮어쓰지 않고 멈춤 — 이전 결과의 목록을 지키려고), 없으면 tmp → rename 으로 복사
if [[ -f "${LIST}" ]]; then
  if [[ "${DRY_RUN}" == 1 ]]; then echo "+ cmp -s ${SRC_LIST} ${LIST}" | tee -a "${LOG}"
  else cmp -s "${SRC_LIST}" "${LIST}" || die "record 의 목록 (${LIST#"${ROOT}"/}) 이 지금 B7 목록과 다름 → 덮어쓰지 않고 멈춤 (다른 B10 폴더로)" 3; fi
else
  run cp "${SRC_LIST}" "${LIST}.tmp" && run mv "${LIST}.tmp" "${LIST}" || die "목록 복사 실패"
fi
if [[ "${GPU_WAIT:-0}" == 1 && "${DRY_RUN}" != 1 && "${DEVICE:-cuda}" != cpu ]]; then
  env PYTHONDONTWRITEBYTECODE=1 bash "$(wd_shell check/gpu_wait.sh)" || die "GPU 가 비지 않음 (gpu_wait)" 75
fi
GPU_N=$([[ "${DEVICE:-cuda}" == cpu ]] && echo 0 || echo 1)
trap 'finish "중단" "null" "신호를 받아 멈춤 (잰 video 는 남음, 같은 명령으로 이어서)"; exit 130' INT TERM
run gpu "${PYE[@]}" timeout --signal=TERM "$(awk -v h="${B10_MAX_HOURS}" 'BEGIN{printf "%d", h*3600}')" \
    ${NICE:+nice -n "${NICE}"} "${PY}" -m utils_local.physical_aware.b10_approx --data_root "${IP2}" --list "${LIST}" \
    --model_key "${MODEL_KEY:-?}" --record_dir "${RECORD_DIR}" --arms "${B10_ARMS}" --T "${T}" --fps "${FPS}" --window center \
    --seed "${B10_SEED}" --batch_size "${B10_BATCH}" --grad_n "${B10_GRAD_N}" --yield_gpu "${YIELD_GPU:-0}" --device "${DEVICE:-cuda}"
rc=$?
[[ ${rc} == 75 ]] && { finish "중단" "null" "다른 GPU 작업에 양보 (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 75; }
[[ ${rc} == 124 ]] && { finish "중단" "null" "시간 상한 B10_MAX_HOURS=${B10_MAX_HOURS} h (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 124; }
[[ ${rc} == 143 || ${rc} == 130 ]] && { finish "중단" "null" "b10_approx 가 신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 130; }
[[ ${rc} == 2 ]] && die "record/<arm>/condition.json 이 다른 조건 (섞지 않음; 다른 arm 이름이나 폴더로)" 2
[[ ${rc} == 0 ]] || die "b10_approx 실패 rc=${rc} (비유한 score 는 record/<arm>/nonfinite.jsonl; 다시 실행하면 잰 video 는 건너뜀)" "${rc}"
run "${PYE[@]}" "${PY}" -m utils_local.physical_aware.b10_report --model_key "${MODEL_KEY:-?}" --data_root "${IP2}" --T "${T}" --fps "${FPS}" --window center --list "${LIST}" --exact "${EXD}/scores.jsonl" \
    --exact_sv_dir "${EXD}/sv" --exact_timing "${EXD}/timing.csv" --record_dir "${RECORD_DIR}" --arms "${B10_ARMS}" \
    --b7_approx_dir "${B7A}" --b7_ks "${B10_B7_KS}" --timing_batch "${B10_BATCH}" --eval_dir "${EVAL_DIR}" --name "${TODO_ID}"
rc=$?; [[ ${rc} == 3 ]] && die "B7·arm 측정 조건이 지금 조건과 다름 (b10_report; 비교 안 함)" 3
[[ ${rc} == 0 ]] || die "b10_report 실패 rc=${rc}" "${rc}"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
IFS=$'\t' read -r v crit msg < <("${PY}" -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['verdict'], json.dumps({'arms': d['criterion'], 'verdict_scene_norm': d['verdict_scene_norm'], 'topk_baseline_first_pass_k': d['topk_baseline_first_pass_k']},
      ensure_ascii=False), d['summary'].replace(chr(9), ' '), sep=chr(9))" "${EVAL_DIR}/${TODO_ID}_table.json")
finish "${v:-실패}" "${crit:-null}" "${msg:-표 읽기 실패}" "${EVAL_DIR}/${TODO_ID}_table.csv" "${EVAL_DIR}/${TODO_ID}_table.json" \
       "${EVAL_DIR}/${TODO_ID}_oracle_topk.csv" "${EVAL_DIR}/${TODO_ID}.png" "${EVAL_DIR}/${TODO_ID}_pairdiff.png" "${EVAL_DIR}/${TODO_ID}_hist.png" "${RECORD_DIR}"
