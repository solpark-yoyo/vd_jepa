#!/bin/bash
# verifier 별 영상 하나 채점 시간·VRAM: ours (VoE) 는 WMReward (ViT-g) 보다 싼가 (GT [보조 실험] detection metric, 2026-12-02)
# =====================================================================================================
# 실험 목표: A6000 한 장에서 s/video (decode 제외·포함)·peak VRAM (alloc·nvidia-smi). 논문 Fig. 11 값은 † 인용 (H100)
# 방법:      metric 마다 새 process (batch 1 영상, warm-up 3 + 20 영상) → record/time_analysis/<metric>.json → results/time_analysis.md
# 선행:      영상 목록 TC_LIST (csv 열 video)·TC_ROOT (보통 physics_iq_best_of_n 의 생성 영상)
# 결과:      workdir/_analysis/physical_aware/verifier_time_cost/{results,record}
# Run:       GPU=2 TC_LIST=<list.csv> TC_ROOT=<폴더> bash <이 shell>    (같은 조건의 json 이 있으면 건너뜀; 같은 명령으로 이어서)    Dry-run: DRY_RUN=1
# =====================================================================================================
set -o pipefail
_self="$(readlink -f "${BASH_SOURCE[0]}")"; _root="$(cd "$(dirname "${_self}")/../../../../.." && pwd -P)" || exit 2
export TMPDIR="${_root}/workdir/online/_tmp" XDG_CACHE_HOME="${_root}/workdir/online/_cache"; [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" || exit 2
[[ -z "${TC_LIST:-}" ]] || TC_LIST="$(realpath -m "${TC_LIST}")"; [[ -z "${TC_ROOT:-}" ]] || TC_ROOT="$(realpath -m "${TC_ROOT}")"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_common.sh" || exit 2
# 1. [Parser]
TC_METRICS="${TC_METRICS:-videomae wm_vitg wm_vitl geo_dinov2 geo_dinov3 geo_cornet geo_vonenet voe}"; TC_N="${TC_N:-20}"
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0
EXP="${TC_EXP:-${ROOT}/workdir/_analysis/physical_aware/verifier_time_cost}"; EXP="$(realpath -m "${EXP}")"; REC="${EXP}/record/time_analysis"
case "${EXP}" in "${ROOT}/workdir/"*) ;; *) echo "[verifier_time_cost] 결과 경로는 workdir/ 안: ${EXP}" >&2; exit 2;; esac
[[ "${GPU:-}" =~ ^[23]$ ]] || { echo "[verifier_time_cost] GPU=2 또는 3 (한 장)" >&2; exit 2; }
[[ -f "${TC_LIST:-}" && -d "${TC_ROOT:-}" ]] || { [[ "${DRY_RUN}" == 1 ]] || { echo "[verifier_time_cost] TC_LIST·TC_ROOT 를 주세요" >&2; exit 2; }; }
[[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]] && { mkdir -p "${REC}"; DETACH=0 setsid nohup bash "${_self}" >> "${REC}/log.txt" 2>&1 < /dev/null & echo "[detach] pid $!"; exit 0; }
# 2. [Run]
if [[ "${DRY_RUN}" != 1 ]]; then mkdir -p "${REC}" "${ROOT}/workdir/online/_locks"; exec 9> "${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock"; flock -n 9 || { echo "[verifier_time_cost] GPU ${GPU} lock 을 다른 실행이 쥠" >&2; exit 2; }; fi
M=utils_local.physical_aware.detection_metric.verifier_time_cost
for m in ${TC_METRICS}; do
  run_cmd "${PY}" -m ${M} measure --metric "${m}" --list "${TC_LIST}" --data_root "${TC_ROOT}" --out "${REC}" --n "${TC_N}" || exit $?
done
run_cmd "${PY}" -m ${M} table --metrics "${TC_METRICS// /,}" --out "${REC}" --results "${EXP}/results" || exit $?
# [Done]
echo "[Done] verifier_time_cost → ${EXP}"
