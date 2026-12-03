#!/bin/bash
# B20·B21·B24·B26·B28 공통 단계 함수 (source 만). 부르는 쪽이 _todo.sh 를 source 하고 ST (stage_times.csv 경로) 를 정한 뒤.
#   stage <이름> <gpu 0|1> <명령…>: 명령을 새 process group (setsid) 으로 뒤에서 돌리고 기다림. gpu 1 이면 GPU_LOCK flock 을 잡은 뒤 실행하고
#     lock 을 잡은 시각부터 gpu_sec 를 셈. ST 에 stage,sec,gpu_sec,rc,finished_utc 한 줄 (sec = wall, lock 기다림 포함).
#   끊김: 이 shell 이 INT·TERM 을 받으면 돌고 있는 단계의 process group 전체에 TERM 을 보내고 끝나기를 기다린 뒤 '중단' 으로 기록 (exit 130).
#     단계가 스스로 130·143 (신호) 으로 끝나도 '중단'. rc 75 (다른 GPU 작업에 양보) 도 '중단' (exit 75). 같은 명령으로 이어서.
#   python 은 PYE·PYC 에 /usr/bin/env 절대 경로로 (H100 image 의 PATH 앞 /root/.local/bin/env 를 피함; _todo.sh 의 env() 는 새 bash 에서 안 보임).
#   gpu_hours_csv <ST>: gpu_sec 합 (시간). cond_guard <파일> <글>: 조건 글이 다르면 멈춤, 없으면 tmp → rename 으로 씀.
STAGE_PID=""; STAGE_NAME=""; STAGE_T0=""; STAGE_TS=""
_stage_row() {   # _stage_row <rc>: 지금 단계의 시간 한 줄 (끊겨도 GPU 시간이 빠지지 않게; Codex r2)
  local gs=""
  [[ -n "${STAGE_TS}" && -s "${STAGE_TS}" ]] && gs=$(( $(date +%s) - $(< "${STAGE_TS}") ))
  [[ -n "${STAGE_TS}" ]] && rm -f "${STAGE_TS}"
  [[ -f "${ST}" ]] || echo "stage,sec,gpu_sec,rc,finished_utc" > "${ST}"
  echo "${STAGE_NAME},$(( $(date +%s) - STAGE_T0 )),${gs},$1,$(date -u +%FT%TZ)" >> "${ST}"
}
_stage_stop() {
  local sig="$1"
  if [[ -n "${STAGE_PID}" ]]; then
    kill -TERM -- "-${STAGE_PID}" 2>/dev/null || kill -TERM "${STAGE_PID}" 2>/dev/null
    wait "${STAGE_PID}" 2>/dev/null
    _stage_row 130
  fi
  finish "중단" null "신호 ${sig} 를 받아 멈춤 (같은 명령으로 이어서)"; exit 130
}
trap '_stage_stop INT' INT
trap '_stage_stop TERM' TERM
stage() {
  local name="$1" g="$2"; shift 2; local rc ts="" cmd
  echo "+ $*" | tee -a "${LOG}"
  [[ "${DRY_RUN}" == 1 ]] && return 0
  STAGE_NAME="${name}"; STAGE_T0=$(date +%s); mkdir -p "$(dirname "${ST}")"
  if [[ "${g}" == 1 ]]; then
    ts="${ST}.gpu_t0.$$"; rm -f "${ts}"
    # --no-fork: flock 이 명령을 같은 process 로 exec → 단계의 process group 에 보낸 TERM 이 측정 process 까지 감 (Codex r2)
    if [[ -n "${GPU_LOCK:-}" ]]; then cmd=(flock --no-fork "${GPU_LOCK}" /bin/bash -c 'date +%s > "$0"; exec "$@"' "${ts}" "$@")
    else cmd=(/bin/bash -c 'date +%s > "$0"; exec "$@"' "${ts}" "$@"); fi
  else cmd=("$@"); fi
  setsid "${cmd[@]}" < /dev/null > >(tee -a "${LOG}") 2>&1 &
  STAGE_TS="${ts}"; STAGE_PID=$!
  wait "${STAGE_PID}"; rc=$?
  STAGE_PID=""
  _stage_row "${rc}"; STAGE_TS=""
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  if [[ ${rc} == 130 || ${rc} == 137 || ${rc} == 143 ]]; then finish "중단" null "${name}: 신호로 멈춤 rc=${rc} (같은 명령으로 이어서)"; exit 130; fi
  return ${rc}
}
gpu_hours_csv() { if [[ -f "$1" ]]; then awk -F, 'NR>1 && $3!="" {s+=$3} END {printf "%.3f", s/3600}' "$1"; else echo 0; fi; }
cond_guard() {
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then
    die "$1 가 지금 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "$2") "$1" | head -6 | tr '\n' ' ')" 2
  fi
  [[ "${DRY_RUN}" == 1 || -f "$1" ]] || { mkdir -p "$(dirname "$1")" && printf '%s\n' "$2" > "$1.tmp.$$" && mv "$1.tmp.$$" "$1"; }
}
