#!/bin/bash
# =====================================================================================================
# Check: PhysVid 추론 전용 conda env `physvid` 만들기 (사용자 승인 2026-11-18). 기존 env (vd · phygen · div_DM …) 는 건드리지 않음.
#   공식 README 순서: python 3.12, torch 2.7.1+cu128, torchvision, psutil, requirements.txt. flash-attn 은 뺌: 공개 wheel 이 glibc 2.32 를 요구 (이 서버 2.31) → VLM 은 sdpa 로 돌림
#   Run:     bash shells/others/check/setup_physvid_env.sh     (끊기면 같은 명령; 이미 설치된 패키지는 pip 이 건너뜀)
#   Dry-run: DRY_RUN=1 …   기록: research_log/physical_aware/physvid_env_freeze_261118.txt
# =====================================================================================================
set -u -o pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 TMPDIR="${HOME}/tmp" PIP_NO_INPUT=1
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; source "${ROOT}/shells/others/_paths.sh" || exit 2; SRC="$(baseline_dir PhysVid)"   # 공식 repo 자리
CONDA="${HOME}/anaconda3/bin/conda"; ENV_DIR="${HOME}/anaconda3/envs/physvid"; PY="${ENV_DIR}/bin/python"
run() { echo "+ $*"; [[ "${DRY_RUN:-0}" == 1 ]] || "$@" || { echo "[physvid_env] 실패: $*" >&2; exit 1; }; }
[[ -x "${PY}" ]] || run "${CONDA}" create -y -n physvid python=3.12
run "${PY}" -m pip install "torch==2.7.1+cu128" "torchvision==0.22.1+cu128" --index-url https://download.pytorch.org/whl/cu128
run "${PY}" -m pip install psutil
run "${PY}" -m pip install -r "${SRC}/requirements.txt"
[[ "${DRY_RUN:-0}" == 1 ]] && { echo "[Done] DRY_RUN"; exit 0; }
"${PY}" -m pip freeze > "${ROOT}/research_log/physical_aware/physvid_env_freeze_261118.txt.tmp" && mv "${ROOT}/research_log/physical_aware/physvid_env_freeze_261118.txt.tmp" "${ROOT}/research_log/physical_aware/physvid_env_freeze_261118.txt"
CUDA_VISIBLE_DEVICES= "${PY}" -c "import torch,diffusers,transformers,outlines;print('torch',torch.__version__,'diffusers',diffusers.__version__,'transformers',transformers.__version__,'outlines ok')" || exit 1
echo "[Done] setup_physvid_env"
