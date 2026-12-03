#!/bin/bash
# TODO 별 shell 공통 (TODO 실험 하나 = shell 하나, agent 없이 실행). exp_main/<topic>/run_<TODO>.sh 가 source.
#   결과 = workdir/exp_main/<topic>/<TODO>/<TODO>.json (+ 그 TODO 의 출력·log/), 한 줄 요약 = research_log/<topic>/LOOP_RESULTS.md 에 덧붙임.
#   환경: B_PYTHON (없으면 shells/others/_common.sh 의 PY), PS_DATA_ROOT, CUDA_VISIBLE_DEVICES, ORI_DIR (code·ckpt·datasets 자리, 기본 ROOT).
#   DRY_RUN=1 = 명령만 출력, DETACH=1 = setsid nohup 으로 뒤에서 (로그 <TODO>/log/<TODO>.log, pid 는 workdir/exp_main/<topic>/runs.pid),
#   FORCE=1 = 조건부 선행 판정 무시. exit: 3 선행 없음, 4 구현 없음, 5 조건부 선행이 '예' 가 아님, 6 판단 불가, 124 시간 상한, 130 신호.
set -o pipefail
TOPIC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../_common.sh
source "${TOPIC_DIR}/../../_common.sh"
TOPIC="${TOPIC:-$(basename "${TOPIC_DIR}")}"
TODO_ID="${TODO_ID:?run_<TODO>.sh 가 TODO_ID 를 정해야 함}"
cd "${ROOT}" && [[ -d utils_local && -d shells ]] || { echo "Error: ROOT (${ROOT}) 에서 실행해야 함" >&2; exit 1; }
ORI_DIR="${ORI_DIR:-}"; PY="${B_PYTHON:-${PY}}"; DRY_RUN="${DRY_RUN:-0}"; FORCE="${FORCE:-0}"
RES_ROOT="${ROOT}/${RES_ROOT_REL:-workdir/exp_main/${TOPIC}}"
RES_DIR="${RES_ROOT}/${TODO_ID}"; LOG_DIR="${RES_DIR}/log"
RES_JSON="${RES_DIR}/${TODO_ID}.json"; LOG="${LOG_DIR}/${TODO_ID}.log"
if [[ "${DRY_RUN}" == 1 ]]; then LOG=/dev/null; else mkdir -p "${RES_DIR}" "${LOG_DIR}"; fi   # DRY_RUN 은 아무것도 쓰지 않음
LOOP="${ROOT}/research_log/${TOPIC}/LOOP_RESULTS.md"
T_START=$(date +%s)
die()  { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "null" "$1"; exit "${2:-1}"; }
env()  { command /usr/bin/env "$@"; }  # H100 base image 의 PATH 앞 /root/.local/bin/env (uv script) 를 피함
run()  { echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@" 2>&1 | tee -a "${LOG}"; return "${PIPESTATUS[0]}"; }
# DETACH=1: 같은 shell 을 뒤에서 다시 띄우고 끝 (pid 는 runs.pid 에 덧붙임)
if [[ "${DETACH:-0}" == 1 ]]; then
  DETACH=0 setsid nohup bash "$0" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID} $(date -u +%FT%TZ)" >> "${RES_ROOT}/runs.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (로그 ${LOG})"; exit 0
fi
need_ori() { ORI_DIR="${ORI_DIR:-${ROOT}}"; [[ -d "${ORI_DIR}" ]] || die "ORI_DIR 가 없음: ${ORI_DIR}" 3; }
# 선행 TODO: 결과 json 이 있어야 하고, 조건부면 verdict 가 "예" 여야 함 (FORCE=1 로 무시)
need_prev() {  # need_prev <TODO> [must_yes]
  local f="${RES_ROOT}/$1/$1.json"
  [[ -f "${f}" ]] || die "선행 $1 결과 없음: ${f} (먼저 bash shells/others/exp_main/${TOPIC}/run_$1.sh)" 3
  if [[ "${2:-}" == must_yes && "${FORCE}" != 1 ]]; then
    grep -q '"verdict": "예"' "${f}" || die "선행 $1 판정이 '예' 가 아님 → 이 TODO 는 조건부라 멈춤 (FORCE=1 로 무시)" 5
  fi
}
# 쓴 GPU 수: GPU_N, 없으면 CUDA_VISIBLE_DEVICES 의 개수. 변수가 없고 DEVICE 가 cpu 가 아니면 1, DEVICE=cpu 면 0
gpu_count() {
  if [[ -n "${GPU_N:-}" ]]; then echo "${GPU_N}"
  elif [[ "${DEVICE:-cuda}" == cpu ]]; then echo 0
  elif [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then echo "${CUDA_VISIBLE_DEVICES}" | awk -F, '{print (NF?NF:0)}'
  else echo 1; fi
}
# finish <verdict 예|아니오|실패|중단> <criterion json value> <한 줄 요약> [결과 파일 …]
finish() {
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN: 결과 안 씀" | tee -a "${LOG}"; return 0; }
  local v="$1" val="$2" msg="$3"; shift 3
  local h; h=$(awk -v s="$(( $(date +%s) - T_START ))" -v g="$(gpu_count)" 'BEGIN{printf "%.2f", s/3600*g}')
  local files=""; (( $# )) && files=$(printf '"%s",' "$@"); files="[${files%,}]"
  printf '{"todo": "%s", "title": "%s", "verdict": "%s", "criterion": %s, "summary": "%s", "gpu_hours": %s, "files": %s, "time": "%s"}\n' \
    "${TODO_ID}" "${TODO_TITLE}" "${v}" "${val}" "${msg//\"/\'}" "${h}" "${files}" "$(date -u +%FT%TZ)" > "${RES_JSON}"
  mkdir -p "$(dirname "${LOOP}")"
  { echo; echo "## ${TODO_ID} ${TODO_TITLE} — $(date -u +%FT%TZ) — ${v}"
    echo "- 결론: ${msg}"; echo "- 판정 기준: ${TODO_CRITERION}"; echo "- 값: ${val}"; echo "- GPU-h: ${h}"
    echo "- 결과: \`${RES_JSON#"${ROOT}"/}\` $*"; } >> "${LOOP}"
  echo "[${TODO_ID}] ${v}: ${msg}"
  echo "[Done] ${TODO_ID} → ${RES_JSON#"${ROOT}"/} (log ${LOG#"${ROOT}"/})"
}
trap 'finish "중단" "null" "신호를 받아 멈춤"; exit 130' INT TERM
echo "[${TODO_ID}] ${TODO_TITLE} | 판정 기준: ${TODO_CRITERION} | root=${ROOT} python=${PY}" | tee -a "${LOG}"
