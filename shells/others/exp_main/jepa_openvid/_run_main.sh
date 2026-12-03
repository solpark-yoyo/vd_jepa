#!/bin/bash
# ===================================================================
#  [offline] 본 측정 (계획서 M1–M3) — VRAM 이 큰 오프라인 서버 (인터넷 없음). ROOT/ 기준, 폴더 번호는 하드코딩하지 않는다.
#  표본 clip 의 JEPA-SCORE 를 GPU 여러 장에 나눠 잰다 (GPU 하나에 shard 하나). 실험 조건은 online/_common.sh 의 Config 그대로.
#    GPUS="0 1 2 3" bash shells/others/exp_main/jepa_openvid/_run_main.sh                   # 전부
#    GPUS="0 1" STEPS="R104" N_MAIN=200 bash shells/others/exp_main/jepa_openvid/_run_main.sh   # 한 단계만, 앞 200 clip 만
#    DRY_RUN=1 bash shells/others/exp_main/jepa_openvid/_run_main.sh                        # 명령만 출력
#  끊기면 같은 명령 (끝난 video 는 건너뜀). 상태 표: bash shells/others/check/monitor.sh
#  단계 (tracker 의 Run ID):
#    R104 원본, T=T_MAIN, 표본 앞 N_MAIN 개 (0 = 전부)            → B1, B3
#    R201–R204 reverse · shuffle · freeze · hflip, 앞 N_SUB 개    → B4
#    R301 WINDOW=start, 앞 N_SUB 개 ; R302 T=T_ALT, 앞 N_SUB 개   → B2
#    R105 major·minor 그림 + nuisance + eps 바닥 ; R205 변형 paired ; R303 재현성 ; 끝에 timing 모음 csv
# ===================================================================
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"; ON="${HERE}"   # 측정 shell (01_measure 등) 은 같은 폴더
# with_env 이름=값… 명령…: `env` 대신 (환경변수를 주고 명령을 그 process 로 실행). PATH 의 env 가 다른 것일 수 있다:
# H100 base image 는 PATH 맨 앞의 /root/.local/bin/env 가 uv 의 PATH 설정 script 라, `env X=1 bash …` 가 아무것도 돌리지 않고 0 으로 끝난다.
with_env() ( while [[ $# -gt 0 && "$1" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do export "${1?}"; shift; done; exec "$@" )
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHON_BIN="${PYTHON_BIN:-${B_PYTHON:-}}"                             # 실행 image 의 python (하네스의 B_PYTHON). 둘 다 없으면 conda env
export CONDA_ROOT="${CONDA_ROOT:-/opt/conda}" CONDA_ENV="${CONDA_ENV:-vd}"
export WAIT_IDLE="${WAIT_IDLE:-0}" YIELD_GPU="${YIELD_GPU:-0}"               # 단독 서버: GPU 를 기다리거나 양보하지 않는다
export DATA_NAME="${DATA_NAME:-jepa_sample}"                               # datasets/openvid/jepa_sample/ (표본 clip)
export LIST="${LIST:-datasets/openvid/jepa_sample/sample_seed=0.csv}"       # 00_sample.sh 가 만든 표본 목록 (이 순서로 측정)
GPUS="${GPUS:-0}"                                                           # 쓸 GPU 번호들 (공백으로 구분)
N_MAIN="${N_MAIN:-0}"; N_SUB="${N_SUB:-200}"; T_MAIN="${T_MAIN:-16}"; T_ALT="${T_ALT:-8}"
STEPS="${STEPS:-R104 R201 R202 R203 R204 R301 R302 R105 R205 R303}"
FAILED=()
step() { STEP="$*"; echo; echo "===== [run_main $(date +%H:%M:%S)] ${STEP} ====="; }
has() { [[ " ${STEPS} " == *" $1 "* ]]; }
measure_all() {   # measure_all 환경변수=값… : GPU 마다 shard 하나를 띄우고 모두 끝나기를 기다린다. 실패는 기록하고 계속 간다
    local gpus=() k pids=() rc=0
    read -r -a gpus <<< "${GPUS}"
    for k in "${!gpus[@]}"; do
        with_env "$@" CUDA_VISIBLE_DEVICES="${gpus[k]}" SHARD_ID="${k}" NUM_SHARDS="${#gpus[@]}" bash "${ON}/01_measure.sh" &
        pids+=("$!")
    done
    for k in "${pids[@]}"; do wait "${k}" || rc=1; done
    [[ ${rc} -ne 0 ]] && { echo "[run_main] 실패: ${STEP}"; FAILED+=("${STEP}"); }
    return 0
}
other() { "$@" || { echo "[run_main] 실패: ${STEP}"; FAILED+=("${STEP}"); }; }
# shellcheck disable=SC1091
run_base() { ( source "${ON}/_cfg.sh" > /dev/null; echo "${run_base}" ); }   # run_base 환경변수는 호출할 때 준다

if has R104; then step "R104 원본 T=${T_MAIN}, 앞 ${N_MAIN} clip (0 = 전부)"; measure_all T="${T_MAIN}" LIMIT="${N_MAIN}"; fi
i=1
for v in reverse shuffle freeze hflip; do
    if has "R20${i}"; then step "R20${i} 변형 ${v} T=${T_MAIN}, 앞 ${N_SUB} clip"; measure_all T="${T_MAIN}" LIMIT="${N_SUB}" TRANSFORM="${v}"; fi
    i=$((i + 1))
done
if has R301; then step "R301 WINDOW=start T=${T_MAIN}, 앞 ${N_SUB} clip"; measure_all T="${T_MAIN}" LIMIT="${N_SUB}" WINDOW=start; fi
if has R302; then step "R302 T=${T_ALT}, 앞 ${N_SUB} clip"; measure_all T="${T_ALT}" LIMIT="${N_SUB}"; fi
if has R105; then
    step "R105 major·minor 그림 (T=${T_MAIN})"; other with_env T="${T_MAIN}" bash "${ON}/02_topk.sh"
    step "R105 nuisance (T=${T_MAIN})"; other with_env T="${T_MAIN}" MODE=nuisance bash "${ON}/04_analyze.sh"
    step "R105 eps 바닥 (T=${T_MAIN})"; other with_env T="${T_MAIN}" MODE=floor bash "${ON}/04_analyze.sh"
fi
if has R205; then step "R205 변형 paired 분석 (T=${T_MAIN})"; other with_env T="${T_MAIN}" MODE=pairs bash "${ON}/04_analyze.sh"; fi
if has R303; then
    A="$(T="${T_MAIN}" run_base)"
    step "R303 재현성: window center 대 start (T=${T_MAIN})"; other with_env MODE=reliability A="${A}" B="$(T="${T_MAIN}" WINDOW=start run_base)" bash "${ON}/04_analyze.sh"
    step "R303 재현성: T=${T_MAIN} 대 T=${T_ALT}"; other with_env MODE=reliability A="${A}" B="$(T="${T_ALT}" run_base)" bash "${ON}/04_analyze.sh"
fi
step "timing 모음 csv"
other with_env TIMING_CSV="${TIMING_CSV:-workdir/jepa_score/timing_all.csv}" bash "${HERE}/../../check/monitor.sh"
step "끝"
if [[ ${#FAILED[@]} -gt 0 ]]; then printf '[run_main] 실패한 단계: %s\n' "${FAILED[@]}"; exit 1; fi
echo "[run_main] 모든 단계 통과"
