#!/bin/bash
# 기능 확인 (M0, online 서버용 짧은 시험): 긴 측정이 아니라 코드가 도는지, video 하나에 걸리는 시간·peak VRAM 을 보는 것.
#   R000 pytest (CPU). 실패하면 여기서 끝낸다.
#   R001 T sweep: 앞 SWEEP_N clip 을 T = SWEEP_T 로 (시간·peak VRAM 이 T 에 따라 어떻게 느는지), T=CHUNK_T 는 JAC_CHUNK=CHUNK_ALT (16) 도
#   R002 T=MAIN_T 로 clip 을 이어서 (R001 결과에 이어서 = 이어서 실행 확인). MAIN_BUDGET_MIN 분 안에 들어가는 수만큼 (R001 의 시간으로 계산)
#   R003 BATCH=2 가 BATCH=1 과 같은 score 를 내는지 (T=SMALL_T, 앞 2 clip)
#   R004 변형 (reverse·shuffle·freeze·hflip) 이 도는지 (T=SMALL_T, 앞 2 clip), 원본과 score 차이
#   R005 major·minor 그림 (T=MAIN_T), 모든 run 의 timing 을 모은 csv, 상태 표
# 측정 단계 하나가 실패해도 다음 단계로 가고 (예: T=16 이 24 GB 에 안 들어감 = 그것도 결과), 끝에 실패한 단계를 모아 exit 1.
# GPU 가 비기를 기다리는 것 (1 분 간격 IDLE_CHECKS 번) 은 첫 측정 앞에서 하고, 그 뒤 단계는 처음 볼 때 비어 있으면 바로 시작한다
# (다른 작업이 한 번이라도 보이면 다시 IDLE_CHECKS 번). 끊기면 같은 명령 (끝난 video 는 건너뜀).
#   tmux new-session -d -s jepa_ov_m0 "bash shells/others/check/run_check.sh 2>&1 | tee -a <로그>"   # ARIS /run-experiment 방식 (screen 이 있으면 screen -dmS)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXP="$(cd "${HERE}/../exp_main/jepa_openvid" && pwd)"   # 측정 shell 자리 (이 파일은 shells/check)
# with_env 이름=값… 명령…: `env` 대신 (환경변수를 주고 명령을 그 process 로 실행). PATH 의 env 가 다른 것일 수 있다:
# H100 base image 는 PATH 맨 앞의 /root/.local/bin/env 가 uv 의 PATH 설정 script 라, `env X=1 bash …` 가 아무것도 돌리지 않고 0 으로 끝난다.
with_env() ( while [[ $# -gt 0 && "$1" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do export "${1?}"; shift; done; exec "$@" )
SWEEP_T="${SWEEP_T:-2 4 8 16}"; SWEEP_N="${SWEEP_N:-2}"; CHUNK_T="${CHUNK_T:-8}"; CHUNK_ALT="${CHUNK_ALT:-16}"; MAIN_T="${MAIN_T:-8}"; SMALL_T="${SMALL_T:-4}"
MAIN_BUDGET_MIN="${MAIN_BUDGET_MIN:-25}"; VARIANTS="${VARIANTS:-reverse shuffle freeze hflip}"
FAILED=(); FIRST=1
step() { STEP="$*"; echo; echo "===== [run_check $(date +%H:%M:%S)] ${STEP} ====="; }
measure() {   # measure 환경변수=값…  : 01_measure.sh 한 번. 실패는 기록하고 계속 간다
    local rc
    if [[ "${FIRST}" == 1 ]]; then with_env "$@" bash "${EXP}/01_measure.sh"; else with_env "$@" IDLE_QUICK=1 bash "${EXP}/01_measure.sh"; fi
    rc=$?; FIRST=0
    [[ ${rc} -ne 0 ]] && { echo "[run_check] 실패 (exit ${rc}): ${STEP}"; FAILED+=("${STEP} (exit ${rc})"); }
    return 0
}
# 아래 f_* 는 _common.sh 의 Config (python, 폴더 이름) 를 읽은 뒤에 도는 작은 함수: in_common f_이름 인자…
# shellcheck disable=SC1091
in_common() { ( source "${EXP}/_cfg.sh" > /dev/null; "$@" ); }
f_base() { echo "workdir/jepa_score/videos=${DATA_NAME}/${model}"; }
f_fps() { echo "${FPS}"; }
f_pytest() { run -m pytest -q utils_local/check/tests/jepa_score -p no:cacheprovider; }
f_fit() { if [[ "${DRY_RUN}" == 1 ]]; then echo 0; else "${PY}" -m utils_local.check.monitor --fit_n "$1" "$2"; fi; }
f_compare() { run -m utils_local.check.monitor --compare "$1" "$2"; }

step "R000 pytest (CPU)"
in_common f_pytest || { echo "[run_check] pytest 실패: GPU 단계는 하지 않음"; exit 1; }
BASE="$(in_common f_base)"; FPS_="$(in_common f_fps)"
for t in ${SWEEP_T}; do
    step "R001 sweep T=${t}, 앞 ${SWEEP_N} clip"
    measure T="${t}" LIMIT="${SWEEP_N}"
done
step "R001 sweep T=${CHUNK_T} JAC_CHUNK=${CHUNK_ALT}, 앞 ${SWEEP_N} clip"
measure T="${CHUNK_T}" LIMIT="${SWEEP_N}" JAC_CHUNK="${CHUNK_ALT}" TAG="chunk${CHUNK_ALT}"
step "R002 T=${MAIN_T} clip 이어서 (${MAIN_BUDGET_MIN} 분 안에 들어가는 수만큼)"
n_main="$(in_common f_fit "${BASE}/T=${MAIN_T}_fps=${FPS_}" "${MAIN_BUDGET_MIN}")"
[[ "${n_main}" =~ ^[0-9]+$ ]] || { echo "[run_check] T=${MAIN_T} 의 시간 기록이 없어 앞 ${SWEEP_N} clip 만 잰다"; n_main="${SWEEP_N}"; }
echo "[run_check] R002 LIMIT=${n_main} (0 = 전부)"
measure T="${MAIN_T}" LIMIT="${n_main}"
step "R003 BATCH=2 (T=${SMALL_T}, 앞 2 clip) 와 BATCH=1 비교"
measure T="${SMALL_T}" LIMIT=2 BATCH=2 TAG=batch2
in_common f_compare "${BASE}/T=${SMALL_T}_fps=${FPS_}" "${BASE}/T=${SMALL_T}_fps=${FPS_}_batch2" || FAILED+=("${STEP}: 비교")
for v in ${VARIANTS}; do
    step "R004 변형 ${v} (T=${SMALL_T}, 앞 2 clip)"
    measure T="${SMALL_T}" LIMIT=2 TRANSFORM="${v}"
    in_common f_compare "${BASE}/T=${SMALL_T}_fps=${FPS_}" "${BASE}/T=${SMALL_T}_fps=${FPS_}_tf=${v}" || FAILED+=("${STEP}: 비교")
done
step "R005 major·minor 그림 (T=${MAIN_T})"
T="${MAIN_T}" NS="${NS:-3,5,9}" bash "${EXP}/02_topk.sh" || FAILED+=("${STEP}")
step "R005 timing 모음 csv"
TIMING_CSV="${TIMING_CSV:-workdir/jepa_score/timing_all.csv}" bash "${HERE}/monitor.sh" || FAILED+=("${STEP}")
step "상태 표"
bash "${HERE}/monitor.sh" || FAILED+=("상태 표에 BAD 표시가 있음")
step "끝"
if [[ ${#FAILED[@]} -gt 0 ]]; then printf '[run_check] 실패한 단계: %s\n' "${FAILED[@]}"; exit 1; fi
echo "[run_check] 모든 단계 통과"
