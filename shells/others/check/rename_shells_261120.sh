#!/bin/bash
# =====================================================================================================
# 실험 shell 이름 바꾸기 + third_party 자리 옮기기 (사용자 2026-11-20): 대응표 research_log/shell_rename_map_261120.tsv
#   Run:     bash shells/others/check/rename_shells_261120.sh                  (기본: 계획만 — 옮길 수·고칠 파일 수, 아무것도 쓰지 않음)
#            bash shells/others/check/rename_shells_261120.sh --diff_dir <폴더> (계획 + 바뀔 파일의 새 내용을 <폴더> 에 씀, 검토용)
#            bash shells/others/check/rename_shells_261120.sh --apply           (실제: mv + 참조 고침, 옛 자리 stub 없음, 여러 번 돌려도 안전)
#            … --no_third_party                                                (shell 만, third_party 는 그대로)
#   거부:    shells/{online,offline}/ shell 이나 third_party code 를 쓰는 process 가 돌고 있으면 --apply 안 함 (exit 3)
#   기록:    research_log/shell_rename_done_261120.tsv   몸통: utils_local/check/rename_shells_261120.py
# =====================================================================================================
DRY_RUN=1; for _a in "$@"; do [[ "${_a}" == --apply ]] && DRY_RUN=0; done
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_common.sh"
cd "${ROOT}" || exit 1
exec env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${B_PYTHON:-${PY}}" -m utils_local.check.rename_shells_261120 --root "${ROOT}" "$@"
