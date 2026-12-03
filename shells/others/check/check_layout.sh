#!/bin/bash
# =====================================================================================================
# Check: ckpt·workdir·shells 경로 규칙 점검 (GPU 없음, 결과를 쓰지 않음). 새 실험 shell 을 만들면 GPU 실행 전에 통과시킨다.
#   하는 것: 대상 shell 을 DRY_RUN 으로 돌려 나온 경로를 utils_local/check/check_layout.py 로 검사
#   Run:     bash shells/others/check/check_layout.sh                (기본 대상: shells/{online,offline}/exp_main/_rows/**/*_wan21.sh)
#            TARGET_GLOB='*_wan.sh' bash shells/others/check/check_layout.sh   (다른 묶음)
# =====================================================================================================
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
source "${ROOT}/shells/others/_common.sh"; PY="${B_PYTHON:-${PY}}"; G="${TARGET_GLOB:-*_wan21.sh}"
mkdir -p "${ROOT}/workdir/_tmp" && D="$(mktemp -d -p "${ROOT}/workdir/_tmp" check_layout.XXXX)" || exit 1; trap 'rm -rf "${D}"' EXIT
set -o pipefail; rc=0; n=0; LOGS=()
TARGETS="$(find shells/online/exp_main/_rows shells/offline/exp_main/_rows -type f -name "${G}" | LC_ALL=C sort)" || { echo "[check_layout] 오류: 대상 찾기 실패" >&2; exit 2; }
while IFS= read -r s; do
  [[ -n "${s}" ]] || continue
  [[ "$(basename "${s}")" == all_rows_* ]] && continue
  l="${D}/$(printf '%s' "${s}" | tr '/' '_').log"; n=$((n + 1)); LOGS+=("${l}")
  DRY_RUN=1 timeout 120 bash "${s}" < /dev/null > "${l}" 2>&1 || { echo "[check_layout] DRY_RUN 실패: ${s}"; tail -n 3 "${l}"; rc=1; }
done <<< "${TARGETS}"
(( n > 0 )) || { echo "[check_layout] 오류: 대상 shell 이 0 개 (TARGET_GLOB=${G})" >&2; exit 2; }
env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.check.check_layout --root "${ROOT}" --logs "${LOGS[@]}" || rc=1
echo "[Done] check_layout: shell ${n} 개, rc ${rc}"; exit "${rc}"
