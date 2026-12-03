#!/bin/bash
# 학습 clip 수 세기
# 폐쇄망의 OpenVid 학습 clip 수와 latent 저장 용량 추정을 출력 (읽기만, GPU 없음). 경로가 다르면 OPENVID_ROOT=<폴더> OPENVID_META=<csv>.
# Run: bash shells/others/check/count_openvid_clips.sh
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
source "${ROOT}/shells/others/_common.sh"; PY="${B_PYTHON:-${PY}}"
exec env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.check.count_openvid --root "${OPENVID_ROOT:-datasets/openvid}" ${OPENVID_META:+--meta "${OPENVID_META}"}
