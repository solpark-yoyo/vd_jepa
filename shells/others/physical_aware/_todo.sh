#!/bin/bash
# 주제 B (physical_aware) online·offline 공통 TODO 틀. shells/<online|offline>/physical_aware/run_<ID>.sh 가
#   TODO_ID 를 정하고 → 자기 _cfg.sh (MODE·값·python) → 이 파일 → B<n>.sh (몸통) 순으로 source.
#   결과 = workdir/_analysis/physical_aware/<ID>/<ID>.json (TODO_LEGACY_ROOT=1 이면 옛 workdir/<MODE>/physical_aware/<ID>/) (+ 출력·log/), 한 줄 요약 = research_log/physical_aware/LOOP_RESULTS.md ([MODE] 표시).
#   DRY_RUN=1 = 명령만 출력, DETACH=1 = setsid nohup 으로 뒤에서 (로그 <ID>/log/<ID>.log, pid 는 workdir/<MODE>/physical_aware/runs.pid),
#   FORCE=1 = 조건부 선행 판정·끝난 결과 건너뛰기 무시. exit: 3 선행 없음·설계 대기, 5 조건부 선행이 '예' 가 아님, 6 판단 불가,
#   75 GPU 를 다른 작업에 양보, 124 시간 상한, 130 신호.
set -o pipefail
COMMON_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# shellcheck source=../../others/_common.sh
source "${COMMON_DIR}/../../others/_common.sh"
TOPIC=physical_aware
MODE="${MODE:?_cfg.sh 가 MODE (online|offline) 를 정해야 함}"
TODO_ID="${TODO_ID:?run_<ID>.sh 가 TODO_ID 를 정해야 함}"
# 짧은 실험 이름 (사용자 규칙 2026-11-16: 보고·log·json 에 "<ID>: <이름>"). 파일·결과 폴더 이름은 그대로 (resume 유지).
declare -A _TODO_NAMES=([B3c]="VJS 보조 loss LoRA (base + λ·VJS)" [B1]="그룹별 VJS 측정" [B2]="그룹별 점수 구분 확인" [B3]="VJS 가중 reward LoRA" [B3b]="VJS 미분 LoRA (DRaFT)"
  [B4]="contrastive VJS reward LoRA" [B5]="VJS LoRA 영상 PGML 평가" [B6]="근사 VJS 구분 확인" [B6_main]="근사 VJS Main 전체"
  [B7]="근사 VJS 타당성 (그룹별 20)" [B9]="LoRA loss 비교" [B10]="근사 VJS 개선" [B11]="VJS 짝 판정 타당성")
TODO_NAME="${TODO_NAME:-${_TODO_NAMES[${TODO_ID}]:-${TODO_ID}}}"
TODO_SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"   # DETACH 다시 실행용: cd 전에 절대 경로로 (Codex r1)
cd "${ROOT}" && [[ -d utils_local && -d shells ]] || { echo "Error: ROOT (${ROOT}) 에서 실행해야 함" >&2; exit 1; }
ORI_DIR="${ORI_DIR:-}"; PY="${B_PYTHON:-${PY}}"; DRY_RUN="${DRY_RUN:-0}"; FORCE="${FORCE:-0}"
# shellcheck source=../../others/_paths.sh
source "${ROOT}/shells/others/_paths.sh"
# 결과 뿌리 (2026-11-18 workdir 규칙): 분석 실험 = workdir/_analysis/physical_aware/<ID>/ (online·offline 같은 자리; 서버가 다름).
#   옛 자리 workdir/<MODE>/physical_aware/<ID>/ 는 TODO_LEGACY_ROOT=1 일 때만. 학습 method 실험 (B9·B13·B14·B17 …) 은 아래 TODO_RUN_DIR 로 따로 줌.
if [[ "${TODO_LEGACY_ROOT:-0}" == 1 ]]; then RES_ROOT="${ROOT}/workdir/${MODE}/${TOPIC}"
else RES_ROOT="$(dirname "$(wd_analysis "${TODO_ID}")")" || { echo "Error: TODO_ID '${TODO_ID}' 로 분석 폴더를 못 만듦" >&2; exit 2; }; fi
RES_DIR="${RES_ROOT}/${TODO_ID}"; LOG_DIR="${RES_DIR}/log"
RES_JSON="${RES_DIR}/${TODO_ID}.json"; LOG="${LOG_DIR}/${TODO_ID}.log"
# TODO_LAYOUT=erc (B9 부터, 2026-11-16 path 규칙): 판정 <ID>/eval/<ID>.json, log <ID>/record/log/<ID>.log. 없으면 위 옛 자리 그대로 (B1–B7).
if [[ "${TODO_LAYOUT:-}" == erc ]]; then LOG_DIR="${RES_DIR}/record/log"; RES_JSON="${RES_DIR}/eval/${TODO_ID}.json"; LOG="${LOG_DIR}/${TODO_ID}.log"; fi
# TODO_RUN_DIR (2026-11-18 workdir 규칙, shells/others/_paths.sh 의 wd_run·wd_analysis): 부르는 쪽이 실행 단위 폴더를 줌 → 판정 <폴더>/eval/<ID>.json,
#   log <폴더>/record/log/<ID>.log, DETACH pid 는 workdir/run.pid (옛 workdir/<MODE>/… 폴더를 만들지 않음).
if [[ -n "${TODO_RUN_DIR:-}" ]]; then
  RES_DIR="${TODO_RUN_DIR}"; LOG_DIR="${RES_DIR}/record/log"; RES_JSON="${RES_DIR}/eval/${TODO_ID}.json"; LOG="${LOG_DIR}/${TODO_ID}.log"
  RES_ROOT="${ROOT}/workdir"; PID_FILE="${ROOT}/workdir/run.pid"
fi
if [[ "${DRY_RUN}" == 1 ]]; then LOG=/dev/null; else mkdir -p "${RES_DIR}" "${LOG_DIR}" "$(dirname "${RES_JSON}")"; fi   # DRY_RUN 은 아무것도 쓰지 않음
LOOP="${ROOT}/research_log/${TOPIC}/LOOP_RESULTS.md"
SELF="shells/${MODE}/${TOPIC}"
T_START=$(date +%s)
die()  { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "null" "$1"; exit "${2:-1}"; }
env()  { command /usr/bin/env "$@"; }  # H100 base image 의 PATH 앞 /root/.local/bin/env (uv script) 를 피함
run()  { echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@" 2>&1 | tee -a "${LOG}"; return "${PIPESTATUS[0]}"; }
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  DETACH=0 setsid nohup bash "${TODO_SELF}" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID} $(date -u +%FT%TZ)" >> "${PID_FILE:-${RES_ROOT}/runs.pid}"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (로그 ${LOG})"; exit 0
fi
need_ori() { ORI_DIR="${ORI_DIR:-${ROOT}}"; [[ -d "${ORI_DIR}" ]] || die "ORI_DIR 가 없음: ${ORI_DIR}" 3; }
need_prev() {  # need_prev <ID> [must_yes]
  local f="${RES_ROOT}/$1/$1.json"
  if [[ ! -f "${f}" && "${DRY_RUN}" == 1 ]]; then echo "[${TODO_ID}] DRY_RUN: 선행 $1 결과 없음 (${f}) — 명령 조립만 계속" >&2; return 0; fi
  [[ -f "${f}" ]] || die "선행 $1 결과 없음: ${f} (먼저 shells/README.md 대응표의 $1 shell)" 3
  if [[ "${2:-}" == must_yes && "${FORCE}" != 1 ]]; then
    grep -q '"verdict": "예"' "${f}" || die "선행 $1 판정이 '예' 가 아님 → 이 TODO 는 조건부라 멈춤 (FORCE=1 로 무시)" 5
  fi
}
gpu_count() {
  if [[ -n "${GPU_N:-}" ]]; then echo "${GPU_N}"
  elif [[ "${DEVICE:-cuda}" == cpu ]]; then echo 0
  elif [[ -n "${CUDA_VISIBLE_DEVICES+set}" ]]; then echo "${CUDA_VISIBLE_DEVICES}" | awk -F, '{print (NF?NF:0)}'
  else echo 1; fi
}
# finish <verdict 예|아니오|판단 불가|실패|중단> <criterion json value> <한 줄 요약> [결과 파일 …]
finish() {
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN: 결과 안 씀" | tee -a "${LOG}"; return 0; }
  local v="$1" val="$2" msg="$3"; shift 3
  local h; h=$(awk -v s="$(( $(date +%s) - T_START ))" -v g="$(gpu_count)" 'BEGIN{printf "%.2f", s/3600*g}')
  local files=""; (( $# )) && files=$(printf '"%s",' "${@#"${ROOT}"/}"); files="[${files%,}]"
  # 판정 json: python json.dump (제목·경로의 따옴표·역슬래시로 json 이 깨지지 않게; criterion·files·EXTRA_JSON 은 json 조각 그대로 넣음) → tmp → rename (2026-11-20 Codex)
  "${PY}" -c 'import json,sys
a=sys.argv[1:]; d={"todo":a[0],"name":a[1],"mode":a[2],"title":a[3],"verdict":a[4],"criterion":json.loads(a[5] or "null"),"summary":a[6],"gpu_hours":float(a[7]),"files":json.loads(a[8]),"time":a[9]}
d.update(json.loads("{"+a[10]+"}") if a[10] else {})
f=open(a[11],"w",encoding="utf-8"); json.dump(d,f,ensure_ascii=False,allow_nan=False); f.write("\n"); f.close()' \
    "${TODO_ID}" "${TODO_NAME}" "${MODE}" "${TODO_TITLE}" "${v}" "${val}" "${msg}" "${h}" "${files}" "$(date -u +%FT%TZ)" "${EXTRA_JSON:-}" "${RES_JSON}.tmp.$$" \
    && mv "${RES_JSON}.tmp.$$" "${RES_JSON}" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패 (${RES_JSON})" >&2; exit 1; }
  mkdir -p "$(dirname "${LOOP}")"
  { echo; echo "## [${MODE}] ${EXP_NAME:-${TODO_ID}}: ${TODO_NAME} (${TODO_ID}) — ${TODO_TITLE} — $(date -u +%FT%TZ) — ${v}"
    echo "- 결론: ${msg}"; echo "- 판정 기준: ${TODO_CRITERION}"; echo "- 값: ${val}"; echo "- GPU-h: ${h}"
    echo "- 결과: \`${RES_JSON#"${ROOT}"/}\`"; } >> "${LOOP}"
  echo "[${TODO_ID}] ${v}: ${msg}"
  echo "[Done] ${TODO_ID} (${MODE}) → ${RES_JSON#"${ROOT}"/} (log ${LOG#"${ROOT}"/})"
}
# TODO_RUN_LOCK=<파일 이름> (몸통이 이 파일을 source 하기 전에 정함; 2026-11-27): 같은 결과 폴더를 두 실행이 함께 쓰지 않게 log·상태 파일을
#   쓰기 전에 RES_DIR/record/<이름> 을 fd 8 로 잡음 (단계 process 도 물려받아 끝까지). 못 잡으면 아무것도 쓰지 않고 exit 2.
if [[ -n "${TODO_RUN_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then
  [[ "${TODO_RUN_LOCK}" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "[${TODO_ID}] TODO_RUN_LOCK 는 파일 이름 하나: '${TODO_RUN_LOCK}'" >&2; exit 2; }
  mkdir -p "${RES_DIR}/record" && exec 8> "${RES_DIR}/record/${TODO_RUN_LOCK}" && flock -n 8 \
    || { echo "[${TODO_ID}] 다른 실행이 이 결과 폴더 (${RES_DIR}) 를 쓰는 중 → 그 실행이 끝난 뒤 같은 명령 (log·상태 파일은 안 건드림)" >&2; exit 2; }
fi
trap 'finish "중단" "null" "신호를 받아 멈춤"; exit 130' INT TERM
echo "[${EXP_NAME:-${TODO_ID}}] ${TODO_NAME} (${TODO_ID}, ${MODE}) ${TODO_TITLE} | 판정 기준: ${TODO_CRITERION} | root=${ROOT} python=${PY}" | tee -a "${LOG}"
