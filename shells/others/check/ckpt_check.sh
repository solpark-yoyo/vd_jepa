#!/bin/bash
# =====================================================================================================
# Check: ckpt/ 가 실험에 필요한 만큼 있는지 (오프라인 서버에서 손으로 복사한 뒤, 실험 전에)
#   기준: utils_local/check/ckpt_manifest.json (offline_only 폴더 = 이 ROOT 에 없으면 "ABS … H100 에서 넣을 것" 으로 표시하고 통과, TODO=<그 TODO> 면 BAD)
#         (파일·크기·주요 가중치 sha256, 어느 TODO 가 쓰는지; 사람이 읽을 판 = research_log/ckpt_structure_261116.md)
#   Run:     bash shells/others/check/ckpt_check.sh                  (전부)
#            TODO=B1 bash shells/others/check/ckpt_check.sh           (그 TODO 가 쓰는 폴더만)
#            SHA=1 bash shells/others/check/ckpt_check.sh             (주요 가중치 sha256 도 다시 계산: 느림)
#   판정:    OK = 빠진 파일·크기 다른 파일·깨진 symlink 없음 (exit 0), 아니면 폴더별 목록 (exit 1)
#   EXTRA:   EXTRA="<명령>" 이면 그 명령도 (pgml: check_ckpt 의 표별 config 확인, shells/others/check/README 참고)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
a=(check); [[ -n "${TODO:-}" ]] && a+=(--todo "${TODO}"); [[ "${SHA:-0}" == 1 ]] && a+=(--sha)
run_cmd "${PY}" -m utils_local.check.ckpt_manifest "${a[@]}"; rc=$?
if [[ -n "${CKPT_EXTRA:-}" ]]; then eval "run_cmd ${CKPT_EXTRA}" || rc=1; fi
echo "[Done] ckpt_check exit ${rc}"; exit ${rc}
