#!/bin/bash
# ===================================================================
#  [online 공통] JEPA_SCORE (V-JEPA 2) 측정 — 이 서버 (RTX 4090 24GB, conda env vd). ROOT/ 에서 실행.
#  폴더 번호는 하드코딩하지 않는다: 실행 시점에 이 shell 이 있는 폴더 (ROOT) 의 이름을 ORI_NAME 으로 저장하고, 경로는 모두 ROOT 기준.
#    bash shells/others/exp_main/imagenet64/01_measure.sh          # ImageNet64 val 전체 (NUM_PER_CLASS=0)
#    NUM_PER_CLASS=50 bash shells/others/exp_main/imagenet64/01_measure.sh
#    DATA=videos DATA_ROOT=<mp4 폴더> T=16 bash shells/others/exp_main/imagenet64/01_measure.sh
#    bash shells/others/exp_main/imagenet64/02_topk.sh             # 01 과 같은 환경변수로 → ${out_dir}/topk
#  실험 조건은 여기서만 정한다. 값 바꾸기: 환경변수. DRY_RUN=1 = 명령만 출력. 끊기면 같은 명령 (끝난 항목은 건너뜀).
# ===================================================================
export PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1 PATH="/usr/local/bin:/usr/bin:/bin:${PATH}"
die() { echo "Error: $*" >&2; exit 1; }
source "$(dirname "${BASH_SOURCE[0]}")/../../_common.sh"; cd "${ROOT}" || exit 1   # ROOT = utils_local·shells 가 있는 폴더, PY (shells/others/_common.sh)
ORI_NAME="$(basename "${ROOT}")"                        # 실행 시점의 ROOT
# =========================== [Config: 모델] ===========================
model="${MODEL:-vjepa2-vitl-fpc64-256}"                 # ckpt 폴더 이름 (HF facebook/vjepa2-vitl-fpc64-256 를 받은 것)
ckpt_root="${CKPT_ROOT:-ckpt/original_ckpt}"
model_key="${MODEL_KEY:-${ckpt_root}/${model}}"         # --model_key
DEVICE="${DEVICE:-cuda}"
# =========================== [Config: 데이터] ===========================
DATA="${DATA:-imagenet64}"                              # imagenet64 | videos
data_root="${DATA_ROOT:-datasets/ori/${DATA}}"          # imagenet64: train_data_batch_*·val_data npz 폴더, videos: clip 폴더
SPLIT="${SPLIT:-val}"                                   # imagenet64 만: train | val
T="${T:-1}"                                             # clip 길이 (image 1, video 16)
STRIDE="${STRIDE:-1}"                                   # videos 만
NUM_PER_CLASS="${NUM_PER_CLASS:-0}"                     # class 마다 앞에서 n 개 (0 = 전부)
LIMIT="${LIMIT:-0}"                                     # 항목 수 상한 (0 = 없음)
# =========================== [Config: 계산] ===========================
BATCH="${BATCH:-4}"                                     # 한 번에 Jacobian 을 구하는 항목 수
JAC_CHUNK="${JAC_CHUNK:-16}"                            # backward 한 번에 묶는 출력 차원 수 (메모리 부족하면 줄임, 0 = 하나씩)
SVD="${SVD:-auto}"                                      # auto | direct (svdvals, jepa_scoring.py) | gram (float64 J J^T, 긴 video)
EPS="${EPS:-1e-6}"
# --------------------------------------------------------------- 폴더 조립
subset="n_per_class=${NUM_PER_CLASS}$([[ "${LIMIT}" != 0 ]] && echo "_limit=${LIMIT}")"
[[ "${DATA}" == imagenet64 ]] && data_tag="imagenet64=${SPLIT}" || data_tag="videos=$(basename "${data_root}")_stride=${STRIDE}"
out_dir="${OUT_DIR:-workdir/jepa_score/${data_tag}/${model}/T=${T}/${subset}}"   # scores.jsonl, args.json, log/, topk/
DRY_RUN="${DRY_RUN:-0}"
STAMP="$(date +%m%d_%H%M)"; LOG=/dev/null
set_log() {   # set_log 폴더: 이 shell 의 로그 = 폴더/{shell 이름}_{시각}.log
    if [[ "${DRY_RUN}" == 1 ]]; then LOG=/dev/null
    else mkdir -p "$1" || die "mkdir $1"; LOG="$1/$(basename "${0%.sh}")_${STAMP}.log"; fi
    echo "[log] ${LOG}"
}
echo "[cfg] ori=${ORI_NAME} root=${ROOT} model_key=${model_key} DEVICE=${DEVICE} DATA=${DATA} data_root=${data_root} T=${T} BATCH=${BATCH} out_dir=${out_dir}"
run() {   # run python 인자…  (DRY_RUN=1 이면 출력만)
    local x s=""; for x in "${PY}" "$@"; do s+="$(printf '%q' "${x}") "; done; echo "+ ${s% }" | tee -a "${LOG}"
    [[ "${DRY_RUN}" == "1" ]] && return 0; "${PY}" "$@" 2>&1 | tee -a "${LOG}"; return "${PIPESTATUS[0]}"
}
