#!/bin/bash
# 영상 짝에서 물리 위반을 가려내는 정확도: GEOPHYS (공식 code 재현) 대 ours (VoE)·WMReward·VideoMAE (GT [보조 실험] detection metric, 2026-12-02)
# =====================================================================================================
# 실험 목표: LikePhys 12 장면·IntPhys 2 4 속성에서 metric 별 짝 정답률 (bootstrap 95% CI)
# Datasets:  datasets/LikePhys, datasets/IntPhys2/Main 의 공식 짝에서 VPA_N 짝씩 (기본 100, 장면·속성 층화; 0 = 전체 800·506)  (IntPhys 2 는 평가에만)
# 방법:      pairs (CPU) → score (GPU, metric 별 영상 점수, 이어 하기) → table (CPU). 재현 GEOPHYS OR 과 논문 값 (98.3 / 93.3) 은 참고 수치 비교 (짝 목록·집계가 다름)
# 선행:      research_log/detection_metric_261202/download.py (가중치·LikePhys), baselines/{GeoPhys,CORnet,vonenet,WMReward}
# 결과:      workdir/_analysis/physical_aware/violation_pair_accuracy/n<짝 수>/{results,eval,record}
# Run:       (논문 LikePhys 650 짝으로 추정한 목록 (invalid_ 위반 제외) + IntPhys 2 VPA_N 짝: VPA_LP650=1)
# Run:       GPU=2 bash <이 shell>      두 GPU: GPU=2,3 VPA_NUM_GPUS=2 …    Dry-run: DRY_RUN=1    Detach: DETACH=1    일부만: VPA_STAGES="table", VPA_METRICS="voe"
# Env:       conda env vd, GPU 2·3 만, YIELD_GPU=0 GPU_WAIT=0, lock workdir/online/_locks/a6000_gpu<n>.lock
# =====================================================================================================
set -o pipefail
_self="$(readlink -f "${BASH_SOURCE[0]}")"; _root="$(cd "$(dirname "${_self}")/../../../../.." && pwd -P)" || exit 2
export TMPDIR="${_root}/workdir/online/_tmp" XDG_CACHE_HOME="${_root}/workdir/online/_cache"; [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" || exit 2
source "$(dirname "${_self}")/../../../../others/_common.sh" || exit 2
# 1. [Parser]
VPA_STAGES="${VPA_STAGES:-pairs score table}"; VPA_NUM_GPUS="${VPA_NUM_GPUS:-1}"; VPA_BATCH="${VPA_BATCH:-4}"; VPA_N="${VPA_N:-100}"; VPA_SEED="${VPA_SEED:-0}"; VPA_REUSE="${VPA_REUSE:-}"; VPA_LP650="${VPA_LP650:-0}"; VPA_DATASETS="${VPA_DATASETS:-likephys intphys2}"
VPA_METRICS="${VPA_METRICS:-geo_dinov2 geo_dinov3 geo_cornet geo_vonenet videomae voe wm_vitl wm_vitg}"
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0; unset SHARD_ID NUM_SHARDS NUM_GPUS
EXP="${VPA_EXP:-${ROOT}/workdir/_analysis/physical_aware/violation_pair_accuracy/$([[ "${VPA_LP650}" == 1 ]] && echo "paper_protocol_lp650_ip$([[ "${VPA_N}" == 0 ]] && echo 506 || echo "${VPA_N}")" || echo "n${VPA_N}")}"; EXP="$(realpath -m "${EXP}")"; REC="${EXP}/record"
case "${EXP}" in "${ROOT}/workdir/"*) ;; *) echo "[violation_pair_accuracy] 결과 경로는 workdir/ 안: ${EXP}" >&2; exit 2;; esac
if [[ " ${VPA_STAGES} " == *" score "* ]]; then
  [[ "${GPU:-}" =~ ^[23](,[23])?$ && "${VPA_NUM_GPUS}" =~ ^[12]$ ]] || { echo "[violation_pair_accuracy] GPU=2 | 3 | 2,3, VPA_NUM_GPUS=1|2" >&2; exit 2; }
  IFS=',' read -r -a _gl <<< "${GPU}"; [[ "${GPU}" != "2,2" && "${GPU}" != "3,3" ]] && (( VPA_NUM_GPUS <= ${#_gl[@]} )) || { echo "[violation_pair_accuracy] VPA_NUM_GPUS > GPU 수" >&2; exit 2; }
  GPU="$(IFS=,; echo "${_gl[*]:0:${VPA_NUM_GPUS}}")"; export CUDA_VISIBLE_DEVICES="${GPU}"
fi
set -- ; [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]] && { mkdir -p "${REC}/log"; DETACH=0 setsid nohup bash "${_self}" >> "${REC}/log/violation_pair_accuracy.log" 2>&1 < /dev/null & echo "$! violation_pair_accuracy $(date '+%F %T')" >> "${ROOT}/workdir/run.pid"; echo "[detach] pid $! → ${REC}/log/violation_pair_accuracy.log"; exit 0; }
: violation_pair_accuracy "${REC}/log/violation_pair_accuracy.log"
# 2. [Run]
if [[ "${DRY_RUN}" != 1 ]]; then mkdir -p "${REC}" "${ROOT}/workdir/online/_locks"; exec 8> "${REC}/.run.lock"; flock -n 8 || { echo "[violation_pair_accuracy] 같은 결과 폴더에 다른 실행" >&2; exit 2; }; fi
[[ " ${VPA_STAGES} " == *" score "* && "${DRY_RUN}" != 1 ]] && { fd=9; for g in "${_gl[@]:0:${VPA_NUM_GPUS}}"; do eval "exec ${fd}> \"${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock\""; flock -n ${fd} || { echo "[violation_pair_accuracy] GPU ${g} lock 을 다른 실행이 쥠" >&2; exit 2; }; fd=$((fd + 1)); done; }
M=utils_local.physical_aware.detection_metric
[[ " ${VPA_METRICS} " == *" geo_dinov3 "* ]] || echo "[violation_pair_accuracy] 알림: geo_dinov3 (gated) 없이 실행 → GEOPHYS 는 3 backbone, 논문 OR 재현 판정은 보류됨"
[[ " ${VPA_STAGES} " == *" pairs "* ]] && { run_cmd "${PY}" -m ${M}.violation_pair_accuracy pairs --n "${VPA_N}" --lp650 "${VPA_LP650}" --seed "${VPA_SEED}" ${VPA_REUSE:+--reuse "${VPA_REUSE}"} --record "${REC}" --datasets "${VPA_DATASETS// /,}" || exit $?; }
if [[ " ${VPA_STAGES} " == *" score "* ]]; then
  for ds in ${VPA_DATASETS}; do
    [[ "${ds}" == likephys ]] && DR="${ROOT}/datasets/LikePhys/data" || DR="${ROOT}/datasets/IntPhys2/Main"
    for m in ${VPA_METRICS}; do
      tk=0; [[ "${m}" == geo_* ]] && tk=1
      run_cmd "${PY}" -m ${M}.score --metric "${m}" --list "${REC}/${ds}/list.csv" --data_root "${DR}" --out "${REC}/${ds}" --tokens ${tk} --batch_size "${VPA_BATCH}" --num_gpus "${VPA_NUM_GPUS}" || exit $?
    done
  done
fi
[[ " ${VPA_STAGES} " == *" table "* ]] && { run_cmd "${PY}" -m ${M}.violation_pair_accuracy table --metrics "${VPA_METRICS// /,}" --record "${REC}" --results "${EXP}/results" --eval "${EXP}/eval" --datasets "${VPA_DATASETS// /,}" || exit $?; }
# [Done]
echo "[Done] violation_pair_accuracy → ${EXP}"
