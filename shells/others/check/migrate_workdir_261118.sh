#!/bin/bash
# ===================================================================
# workdir 옛 구조 (workdir/{online,main_results,exp_add,exp_main}/…) → 새 구조 (owner 2026-11-18; 규칙 = shells/others/_paths.sh 머리말) 옮기기
# Run:     DRY_RUN=1 bash shells/others/check/migrate_workdir_261118.sh   (기본; 목록만 → research_log/physical_aware/migrate_workdir_261118_plan.tsv)
#          DRY_RUN=0 bash shells/others/check/migrate_workdir_261118.sh   (실제: rename 만, 덮어쓰기·삭제 없음, 기록 …_done.tsv, 여러 번 돌려도 안전)
#          MOVE_CKPT_REF=1 …  CogVideoX 학습 data 캐시 (latents·repa_teacher·rw) 도 옮기고 ckpt/lora_ckpt 의 LoRA .json 안 옛 경로를 다시 씀 (기본 hold)
# 조건:    run_B<N>.sh 가 돌고 있으면 실제 실행 거부. 옮긴 뒤: 각 run shell 을 DRY_RUN 으로 돌려 끝난 단위를 건너뛰는지 (resume) 확인.
# 몸통:    utils_local/check/migrate_workdir_261118.py
# ===================================================================
DRY_RUN="${DRY_RUN:-1}"   # _common.sh 가 기본 0 을 넣기 전에: 값을 주지 않으면 목록만 (Codex r1)
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_common.sh"
cd "${ROOT}" || exit 1
PY="${B_PYTHON:-$(pick_python)}"
ARGS=(--root "${ROOT}"); [[ "${DRY_RUN}" == 0 ]] && ARGS+=(--run)
echo "[migrate_workdir_261118] DRY_RUN=${DRY_RUN} MOVE_CKPT_REF=${MOVE_CKPT_REF:-0}"
exec env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 MOVE_CKPT_REF="${MOVE_CKPT_REF:-0}" "${PY}" -m utils_local.check.migrate_workdir_261118 "${ARGS[@]}"
