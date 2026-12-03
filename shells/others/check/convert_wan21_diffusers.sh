#!/bin/bash
# =====================================================================================================
# Check: Wan2.1-T2V-1.3B 원본 → diffusers 폴더 ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers (CPU, 다운로드 없음, 약 18 GB 씀)
#   Run:     bash shells/others/check/convert_wan21_diffusers.sh     (끊기면 같은 명령; 끝난 부품은 건너뜀)
#   Dry-run: DRY_RUN=1 bash shells/others/check/convert_wan21_diffusers.sh
#   주의:    PC 로 ckpt 를 전송하는 동안에는 돌리지 않는다 (전송 목록에 끼어들 수 있음)
# =====================================================================================================
set -o pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 CUDA_VISIBLE_DEVICES=
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_common.sh"; PY="${B_PYTHON:-${PY}}"; O="ckpt/original_ckpt/ours"
exec env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.check.convert_wan21_diffusers --src "${O}/Wan2.1-T2V-1.3B" --te_src "${O}/Wan2.2-TI2V-5B-Diffusers" --out "${O}/Wan2.1-T2V-1.3B-Diffusers" \
  $([[ "${DRY_RUN:-0}" == 1 ]] && echo --dry_run)
