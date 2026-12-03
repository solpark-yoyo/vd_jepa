#!/bin/bash
# =====================================================================================================
# Check: 단위 시험 (CPU) — utils_local/check/tests 아래 전부, 또는 TESTS=<폴더·파일…>
#   목적: code 가 바뀐 뒤 계산·shell DRY_RUN 이 그대로인지 (GPU·가중치·data 불필요)
#   Run:     bash shells/others/check/pytest.sh                 (TESTS="utils_local/check/tests/<pkg>" 로 일부만, ARGS="-k 이름" 추가 인자)
#   Dry-run: DRY_RUN=1 bash shells/others/check/pytest.sh
#   Env:     B_PYTHON 또는 image / conda env vd 의 python (shells/others/_common.sh)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
TESTS="${TESTS:-utils_local/check/tests}"; ARGS="${ARGS:-}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-}" PYTHONDONTWRITEBYTECODE=1
echo "[pytest] root=${ROOT} python=${PY} tests=${TESTS}"
# shellcheck disable=SC2086
run_cmd "${PY}" -m pytest -q -p no:cacheprovider ${TESTS} ${ARGS}
rc=$?; echo "[Done] pytest exit ${rc}"; exit ${rc}
