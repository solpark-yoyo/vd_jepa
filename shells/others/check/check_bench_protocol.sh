#!/bin/bash
# =====================================================================================================
# Check: 벤치마크 protocol 점검 (GPU 없음, 결과를 쓰지 않음). 벤치마크마다 자기 공식 prompt 로 영상을 따로 생성해 그 평가기로만 채점하는지.
#   하는 것: 대상 shell 을 DRY_RUN 으로 돌려 나온 명령을 utils_local/check/check_bench_protocol.py 로 검사 (setting 접두 · --prompts · offline prompt 수)
#   Run:     bash shells/others/check/check_bench_protocol.sh
#   대상:    shells/{online,offline}/exp_main/_all/{all_methods_wan22,all_methods_wan21,all_methods_cogvideox,main_table_wan21,extra_benches_*}.sh
# =====================================================================================================
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_common.sh"; PY="${B_PYTHON:-${PY}}"
D="$(mktemp -d -p "${TMPDIR:-${HOME}/tmp}" check_bench.XXXX)" || exit 1; trap 'rm -rf "${D}"' EXIT
rc=0; n=0; LOGS=()
while IFS= read -r s; do
  l="${D}/$(printf '%s' "${s}" | tr '/' '_').log"; n=$((n + 1)); LOGS+=("${s}=${l}")
  DRY_RUN=1 timeout 300 bash "${s}" < /dev/null > "${l}" 2>&1 || { echo "[check_bench_protocol] DRY_RUN 실패: ${s}"; tail -n 3 "${l}"; rc=1; }
done < <(for m in online offline; do P="shells/${m}/exp_main/_all"; for f in all_methods_wan22 all_methods_wan21 all_methods_cogvideox main_table_wan21; do [[ -f "${P}/${f}.sh" ]] && echo "${P}/${f}.sh"; done; ls "${P}"/extra_benches_*.sh 2>/dev/null; done)
env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.check.check_bench_protocol --root "${ROOT}" --logs "${LOGS[@]}" || rc=1
echo "[Done] check_bench_protocol: shell ${n} 개, rc ${rc}"; exit "${rc}"
