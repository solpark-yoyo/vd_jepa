#!/bin/bash
# =====================================================================================================
# Check: GPU 가 빌 때까지 기다림 (utils_local/check/gpu_guard) — 공용 서버에서 GPU 작업 앞에
#   기준: memory.used < IDLE_MAX_MIB 이고 compute 프로세스 0 이 IDLE_CHECKS 번 연속 (IDLE_INTERVAL 초 간격; 기본 30 × 60 s = 30 분)
#   Run:     bash shells/others/check/gpu_wait.sh && bash shells/others/exp_main/<topic>/run_<TODO>.sh
#   Env:     CUDA_VISIBLE_DEVICES (보는 GPU), IDLE_CHECKS IDLE_INTERVAL IDLE_MAX_MIB IDLE_TIMEOUT_MIN (0 = 계속) IDLE_QUICK
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
run_cmd "${PY}" -m utils_local.check.gpu_guard --checks "${IDLE_CHECKS:-30}" --interval "${IDLE_INTERVAL:-60}" \
    --max_used_mib "${IDLE_MAX_MIB:-1024}" --timeout_min "${IDLE_TIMEOUT_MIN:-0}" --quick "${IDLE_QUICK:-0}"
rc=$?; echo "[Done] gpu_wait exit ${rc}"; exit ${rc}
