#!/bin/bash
# =====================================================================================================
# Exp: B2 (online) `검증 실험` JEPA Score 가 physical plausibility 와 대응하는가 — online B1 의 결과로 (CPU)
# 목적: JEPA Score 가 물리적 타당성을 반영하는 양인지 확인하고자 한다 (offline full_vjs_separates_phys_v1.sh 와 같은 code).
# 판정 기준: 예 = 두 집합의 score 가 일관되게 다름 (부호 검정 p<0.05, |AUROC−0.5| ≥ 0.1, 두 방향 일치)
# 선행: online B1 (예), 같은 SPLIT·T·FPS 의 측정이 끝나 있어야 함 (FORCE=1 로 무시)
# Run:     bash shells/others/exp_main/physical_aware/online/full_vjs_separates_phys_v1.sh      (T 는 online B1 과 같게, 기본 8)
# Dry-run: DRY_RUN=1 bash …/online/run_B2.sh
# 결과:    workdir/exp_main/physical_aware/online/B2/{B2.json, B2_detail.json, B2_floor/}
# =====================================================================================================
# 1. [Parser]
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export RES_ROOT_REL="${RES_ROOT_REL:-workdir/exp_main/physical_aware/online}"
export T="${T:-8}" FPS="${FPS:-4}" CUDA_VISIBLE_DEVICES=""
export B_PYTHON="${B_PYTHON:-$(conda info --base 2>/dev/null || echo "${HOME}/anaconda3")/envs/${CONDA_ENV:-vd}/bin/python}"
export PYTHONNOUSERSITE=1
# 2. [Run]
nice -n "${NICE:-10}" bash "${HERE}/../full_vjs_separates_phys_v1.sh" "$@"; rc=$?
# [Done]
echo "[run_B2 online] exit ${rc} → ${RES_ROOT_REL}/B2/ (B2.json, B2_detail.json)"; exit ${rc}
