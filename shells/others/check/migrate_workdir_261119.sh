#!/bin/bash
# ===================================================================
# workdir 2026-11-18 구조 (workdir/<ckpt>/<method>/…/{results,eval,record}/<setting>) → 2026-11-19 구조 (workdir/<mode>/exp_main/<ckpt>/…) 옮기기
#   규칙: research_log/physical_aware/WORKDIR_LAYOUT_261119.md · shells/others/_paths.sh 머리말
# Run:     bash shells/others/check/migrate_workdir_261119.sh --mode offline                        (기본 DRY_RUN: 계획만 출력, 아무것도 쓰지 않음)
#          bash shells/others/check/migrate_workdir_261119.sh --mode offline --apply                (실제: rename 만, 덮어쓰기·삭제 없음, 여러 번 돌려도 안전)
#          … --train_list <학습 목록 csv>                                                            (list.csv 가 같은 rw 캐시 이름에 _list=<8 hex> 를 붙임)
# Env:     실제 실행은 --apply 로만 정함 (DRY_RUN 환경변수로 옮기지 않음). --mode (online|offline) 는 필수. --apply 가 없으면 HOME·cache·TMPDIR 폴더도 만들지 않음.
# 종료:    0 정상 · 1 충돌·실패 항목 있음 (건너뛰고 기록) · 2 인자·state 오류 · 3 run_*.sh 가 돌고 있음 · 130 끊김 (같은 명령으로 이어서)
# 기록:    workdir/_migrate_261119/{moves.tsv, state.json, report_<시각>.tsv}
# 몸통:    utils_local/check/migrate_workdir_261119.py
# ===================================================================
DRY_RUN=1; for _a in "$@"; do [[ "${_a}" == --apply ]] && DRY_RUN=0; done   # _runtime_env.sh 는 DRY_RUN=1 이면 mkdir 을 하지 않음
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_common.sh"
cd "${ROOT}" || exit 1
PY="${B_PYTHON:-$(pick_python)}"
exec env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 CUDA_VISIBLE_DEVICES= "${PY}" -m utils_local.check.migrate_workdir_261119 --root "${ROOT}" "$@"
