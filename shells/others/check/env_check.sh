#!/bin/bash
# =====================================================================================================
# Check: 환경 — env/requirements.txt 의 package 가 이 python 에 있는지 (version 포함) + 핵심 module import
#   Run:     bash shells/others/check/env_check.sh            (REQ=<다른 requirements> IMPORTS=torch,av)
#   출력:    workdir/check/env_check_<python 이름>.json , 판정 OK | MISSING_ONLY | CONFLICT (exit 0 = OK)
#   Env:     B_PYTHON 또는 image / conda env vd 의 python
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
source "${ROOT}/shells/others/_paths.sh" || exit 2; ENVD="$(env_dir)"   # env 자리 (ROOT/env 또는 ROOT 옆; 2026-11-27)
[[ -f "${ENVD}/requirements_code.txt" ]] && REQ="${REQ:-${ENVD}/requirements_code.txt}"   # code 가 import 하는 목록 (있으면), 없으면 image build 목록
REQ="${REQ:-${ENVD}/requirements.txt}"; IMPORTS="${IMPORTS:-torch,numpy}"
OUT="${OUT:-workdir/check/env_check_$(echo "${PY}" | tr '/' '_' | sed 's/^_//').json}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "$(dirname "${OUT}")"
run_cmd "${PY}" -m utils_local.check.env_check --req "${REQ}" --import_mods "${IMPORTS}" --json_out "${OUT}"
rc=$?; echo "[Done] env_check exit ${rc} → ${OUT}"; exit ${rc}
