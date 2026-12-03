#!/bin/bash
# ===================================================================
#  [online 공통] OpenVid video 의 JEPA-SCORE (V-JEPA 2) 측정 — 이 서버 (RTX 4090 24GB, conda env vd). ROOT/ 기준.
#  폴더 번호는 하드코딩하지 않는다: 이 shell 이 있는 폴더 (ROOT) 의 이름을 ORI_NAME 으로 쓰고, 경로는 모두 ROOT 기준.
#    bash shells/others/exp_main/jepa_openvid/01_measure.sh                    # datasets/openvid/pilot_clips 의 모든 clip, T=16, 4 fps
#    T=8 LIMIT=2 bash shells/others/exp_main/jepa_openvid/01_measure.sh        # 앞 2 개만
#    DATA_NAME=jepa_sample LIST=datasets/openvid/jepa_sample/sample.csv bash shells/others/exp_main/jepa_openvid/01_measure.sh
#    bash shells/others/exp_main/jepa_openvid/02_topk.sh                       # 01 과 같은 환경변수 → ${out_dir}/topk (major·minor)
#    bash shells/others/check/monitor.sh                    # 상태 표 (ARIS /monitor-experiment 순서)
#    MODE=pairs bash shells/others/exp_main/jepa_openvid/04_analyze.sh         # 끝난 측정의 분석 (pairs | reliability | nuisance | floor)
#  실험 조건은 여기서만 정한다. 값 바꾸기: 환경변수. DRY_RUN=1 = 명령만 출력. 끊기면 같은 명령 (끝난 video 는 건너뜀).
# ===================================================================
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PATH="/usr/local/bin:/usr/bin:/bin:${PATH}"
die() { echo "Error: $*" >&2; exit 1; }
PYTHON_BIN="${PYTHON_BIN:-}"                            # 비우면 conda env 의 python. 값을 주면 conda 없이 그 python 을 씀 (오프라인 실행 image)
if [[ -n "${PYTHON_BIN}" ]]; then
    PY="$(command -v "${PYTHON_BIN}")" || die "PYTHON_BIN=${PYTHON_BIN}"
    [[ "${PY}" == /* ]] || PY="${PWD}/${PY}"            # 아래에서 ROOT 로 옮겨 가므로 절대경로로
else
    CONDA_ROOT="${CONDA_ROOT:-${HOME}/anaconda3}"; CONDA_ENV="${CONDA_ENV:-vd}"
    [[ -f "${CONDA_ROOT}/etc/profile.d/conda.sh" ]] || die "CONDA_ROOT=${CONDA_ROOT}"
    # shellcheck disable=SC1091
    source "${CONDA_ROOT}/etc/profile.d/conda.sh"; conda activate "${CONDA_ENV}" || exit 1
    PY="$(command -v python)"
fi
source "$(dirname "${BASH_SOURCE[0]}")/../../_common.sh"; cd "${ROOT}" || exit 1   # ROOT = utils_local·shells 가 있는 폴더, PY (shells/others/_common.sh)
ORI_NAME="$(basename "${ROOT}")"                        # 실행 시점의 ROOT
# =========================== [Config: 모델] ===========================
model="${MODEL:-vjepa2-vitl-fpc64-256}"                 # ckpt 폴더 이름 (HF facebook/vjepa2-vitl-fpc64-256 를 받은 것)
ckpt_root="${CKPT_ROOT:-ckpt/original_ckpt}"
model_key="${MODEL_KEY:-${ckpt_root}/${model}}"         # --model_key
DEVICE="${DEVICE:-cuda}"
# =========================== [Config: 데이터] ===========================
DATA_NAME="${DATA_NAME:-pilot_clips}"                   # datasets/openvid/ 아래 clip 폴더 이름
data_root="${DATA_ROOT:-datasets/openvid/${DATA_NAME}}" # video 파일 폴더
LIST="${LIST:-}"                                        # 'video' 열이 있는 csv (그 순서로 측정); 비우면 폴더의 모든 video (이름순)
LIMIT="${LIMIT:-0}"                                     # 목록 앞에서 n 개만 (0 = 전부). 결과 폴더는 같아서 n 을 늘리면 이어서 잰다
T="${T:-16}"                                            # clip frame 수 (V-JEPA 2 학습 본 단계 = 16)
FPS="${FPS:-4}"                                         # frame 뽑는 속도 (V-JEPA 2 학습 = 4 fps → 16 frame = 약 4 초)
STRIDE="${STRIDE:-0}"                                   # > 0 이면 FPS 대신 원본 frame 간격을 고정
WINDOW="${WINDOW:-center}"                              # clip 을 video 의 어디서 뽑나: center | start
[[ "${WINDOW}" =~ ^[0-9]+$ ]] && WINDOW=center            # GNU screen 은 창 번호를 WINDOW 로 내보낸다: 숫자는 우리 값이 아니다
TRANSFORM="${TRANSFORM:-none}"                          # 뽑은 frame 에 주는 변형: none | reverse (거꾸로) | shuffle (순서 섞기) | freeze (가운데 frame 만) | hflip (좌우 반전, 대조용)
TRANSFORM_SEED="${TRANSFORM_SEED:-0}"                   # shuffle 순서의 seed (video 이름과 함께 씀)
# =========================== [Config: 계산] ===========================
BATCH="${BATCH:-1}"                                     # 한 번에 Jacobian 을 구하는 video 수 (1 이어야 timing.csv 가 video 하나의 값)
JAC_CHUNK="${JAC_CHUNK:-8}"                             # backward 한 번에 묶는 출력 차원 수 (GPU 메모리 부족이면 코드가 반으로 줄여 다시 함)
SVD="${SVD:-gram}"                                      # gram = float64 J J^T 의 고유값 (T 와 상관없이 같은 계산, 4 GiB 넘는 J 는 RAM 에 둠) | direct = svdvals(J) | auto
EPS="${EPS:-1e-6}"
MIN_FREE_RAM_GIB="${MIN_FREE_RAM_GIB:-4}"               # J (T=16 이면 12.0 GiB) 를 RAM 에 둘 때 남겨 둘 여유
SHARD_ID="${SHARD_ID:-0}"; NUM_SHARDS="${NUM_SHARDS:-1}" # 목록을 여러 프로세스·GPU 로 나눌 때
# =========================== [Config: GPU 공유 (online)] ===========================
WAIT_IDLE="${WAIT_IDLE:-1}"                             # 1 = 시작 전에 GPU 가 비기를 기다림 (memory.used < 1024 MiB, compute 프로세스 0, 1 분 간격 30 번 = 30 분 연속)
IDLE_CHECKS="${IDLE_CHECKS:-30}"; IDLE_INTERVAL="${IDLE_INTERVAL:-60}"; IDLE_MAX_MIB="${IDLE_MAX_MIB:-1024}"
IDLE_QUICK="${IDLE_QUICK:-0}"                           # > 0 = 처음 볼 때부터 비어 있으면 그 횟수만 확인 (우리 앞 단계가 방금 끝난 경우). 다른 작업이 한 번이라도 보이면 IDLE_CHECKS 전부
IDLE_TIMEOUT_MIN="${IDLE_TIMEOUT_MIN:-0}"               # 0 = 계속 기다림
YIELD_GPU="${YIELD_GPU:-1}"                             # 1 = video 사이에 다른 사용자 GPU 작업이 보이면 멈추고 (exit 75) 다시 비기를 기다림
# --------------------------------------------------------------- 폴더 조립
TAG="${TAG:-}"                                          # 결과 폴더 꼬리표 (시험용: chunk16, batch2 …)
cond=""; [[ "${STRIDE}" != 0 ]] && cond="_stride=${STRIDE}"; [[ "${WINDOW}" != center ]] && cond="${cond}_win=${WINDOW}"   # 기본값이 아닌 조건은 폴더 이름에 (조건이 다른 score 가 한 폴더에 섞이지 않게)
tf=""; [[ "${TRANSFORM}" != none ]] && tf="_tf=${TRANSFORM}"
run_base="workdir/jepa_score/videos=${DATA_NAME}/${model}/T=${T}_fps=${FPS}${cond}"   # 변형·꼬리표가 없는 원본 run 폴더
out_dir="${OUT_DIR:-${run_base}${tf}${TAG:+_${TAG}}}"   # scores.jsonl, timing.csv, sv/, emb/, progress.json, condition.json, log/, topk/, analysis/
DRY_RUN="${DRY_RUN:-0}"
STAMP="$(date +%m%d_%H%M%S)"; LOG=/dev/null
set_log() {   # set_log 폴더: 이 shell 의 로그 = 폴더/{shell 이름}_{시각}.log
    if [[ "${DRY_RUN}" == 1 ]]; then LOG=/dev/null
    else mkdir -p "$1" || die "mkdir $1"; LOG="$1/$(basename "${0%.sh}")_${STAMP}$([[ "${NUM_SHARDS}" != 1 ]] && echo "_s${SHARD_ID}of${NUM_SHARDS}").log"; fi   # shard 마다 로그 하나
    echo "[log] ${LOG}"
}
echo "[cfg] ori=${ORI_NAME} root=${ROOT} model_key=${model_key} DEVICE=${DEVICE} data_root=${data_root} LIST=${LIST:-(all)} T=${T} FPS=${FPS} TRANSFORM=${TRANSFORM} BATCH=${BATCH} JAC_CHUNK=${JAC_CHUNK} out_dir=${out_dir}"
run() {   # run python 인자…  (DRY_RUN=1 이면 출력만)
    local x s=""; for x in "${PY}" "$@"; do s+="$(printf '%q' "${x}") "; done; echo "+ ${s% }" | tee -a "${LOG}"
    [[ "${DRY_RUN}" == "1" ]] && return 0; "${PY}" "$@" 2>&1 | tee -a "${LOG}"; return "${PIPESTATUS[0]}"
}
