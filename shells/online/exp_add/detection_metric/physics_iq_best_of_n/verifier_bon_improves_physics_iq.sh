#!/bin/bash
# verifier 로 고른 best-of-N 이 Physics-IQ 점수를 올리는가 — Wan2.2-TI2V-5B I2V (GT [보조 실험] [vd_jepa: aux] Physics-IQ best-of-N, 2026-12-02)
# =====================================================================================================
# 실험 목표: 장면마다 후보 N 개 (Wan2.2-TI2V-5B, switch frame 한 장 조건, 5 초) 를 verifier (VideoMAE · WMReward · GEOPHYS · ours VoE) 로 하나 골라
#            공식 Physics-IQ (original) 점수가 Baseline (k = 0) 보다 오르는지 (paired bootstrap 95 % CI, sign test). Random · Oracle (영상별 점수 최대) 은 비교용.
# 판정 기준: Δ PhysIQ 의 95 % CI 가 0 보다 위. 선행: datasets/PhysicsIQ (GCS physics-iq-benchmark) 다운로드, utils_local.physical_aware.detection_metric.score.
# 방법:      scenes [CPU] 198 → n 장면-시점 (범주·시점 층화)      gen [GPU] 후보 mp4 (results/cand/k<kk>/<공식 이름>)
#            eval   [CPU] 후보 전부의 공식 지표                   score [GPU] verifier 점수 (metric 마다)      table [CPU] 표·CI·Spearman
# 결과:      workdir/_analysis/physical_aware/physics_iq_best_of_n/<장면 수>x<N>_<H>x<W>x<T>/{results,eval,record}
# Run:       GPU=2 bash shells/online/exp_add/detection_metric/physics_iq_best_of_n/verifier_bon_improves_physics_iq.sh      (끊기면 같은 명령)
#            두 GPU: GPU=2,3 NUM_GPUS=2 …     Dry-run: DRY_RUN=1 …     Detach: DETACH=1 …     일부 단계: STAGES="eval table" … (GPU 없이)
# Env:       N_SCENES 66 · N_CAND 8 · H 704 W 1280 T 121 (모델 기본; 480×832 는 token 약 0.44 배) · NFE 50 · BATCH 1 · EVAL_WORKERS 4 (공식 주의: 하나가 최대 약 9 GB RAM)
#            SCORE_METRICS (geo_dinov3 은 gated: 가중치가 없으면 score 가 exit 4 → 그 metric 만 건너뜀, 표에 적힘)
#            A6000 48 GB, conda env vd. 서버 규칙: GPU 2·3 만, YIELD_GPU=0 GPU_WAIT=0. 시간·VRAM 은 record/gen/gen_log.jsonl.
# =====================================================================================================
set -o pipefail
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../.." && pwd -P)" || exit 2
export TMPDIR="${_root}/workdir/online/_tmp" XDG_CACHE_HOME="${_root}/workdir/online/_cache"; [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" || exit 2; unset _root
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_common.sh" || exit 2
# 1. [Parser]
STAGES="${STAGES:-scenes gen eval score table}"; N_SCENES="${N_SCENES:-66}"; N_CAND="${N_CAND:-8}"; H="${H:-704}"; W="${W:-1280}"; T="${T:-121}"; NFE="${NFE:-50}"; BATCH="${BATCH:-1}"
SCENE_SEED="${SCENE_SEED:-0}"; EVAL_WORKERS="${EVAL_WORKERS:-4}"; CPU_OFFLOAD="${CPU_OFFLOAD:-1}"; VAE_TILING="${VAE_TILING:-0}"; N_BOOT="${N_BOOT:-10000}"; SCORE_BATCH="${SCORE_BATCH:-4}"
SCORE_METRICS="${SCORE_METRICS:-videomae wm_vitg wm_vitl voe geo_dinov2 geo_cornet geo_vonenet geo_dinov3}"; NG="${NUM_GPUS:-1}"; TAG=physics_iq_best_of_n
for v in "${N_SCENES}" "${N_CAND}" "${H}" "${W}" "${T}" "${NFE}" "${BATCH}" "${EVAL_WORKERS}" "${NG}" "${N_BOOT}" "${SCORE_BATCH}"; do [[ "${v}" =~ ^[1-9][0-9]*$ ]] || { echo "[${TAG}] 양의 정수가 아님: ${v}" >&2; exit 2; }; done
for s in ${STAGES}; do case "${s}" in scenes|gen|eval|score|table) ;; *) echo "[${TAG}] 모르는 stage: ${s}" >&2; exit 2;; esac; done
for m in ${SCORE_METRICS}; do case "${m}" in videomae|wm_vitg|wm_vitl|voe|geo_dinov2|geo_cornet|geo_vonenet|geo_dinov3) ;; *) echo "[${TAG}] 모르는 metric: ${m}" >&2; exit 2;; esac; done
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
NEED_GPU=0; [[ " ${STAGES} " == *" gen "* || " ${STAGES} " == *" score "* ]] && NEED_GPU=1
if [[ "${NEED_GPU}" == 1 ]]; then
  [[ "${GPU:-}" == 2 || "${GPU:-}" == 3 || "${GPU:-}" == 2,3 ]] || { echo "[${TAG}] GPU=2 · 3 · 2,3 만 (GPU=${GPU:-없음})" >&2; exit 2; }
  IFS=',' read -r -a _gl <<< "${GPU}"; (( NG <= ${#_gl[@]} )) || { echo "[${TAG}] NUM_GPUS=${NG} > GPU 목록 ${#_gl[@]} 개" >&2; exit 2; }
  _gl=("${_gl[@]:0:${NG}}"); GPU="$(IFS=,; echo "${_gl[*]}")"; export CUDA_VISIBLE_DEVICES="${GPU}"
fi
export YIELD_GPU=0 GPU_WAIT=0 PYTHONDONTWRITEBYTECODE=1; unset SHARD_ID NUM_SHARDS NUM_GPUS
[[ -z "${GPU:-}" ]] || export GPU
export STAGES N_SCENES N_CAND H W T NFE BATCH
EXP="${ROOT}/workdir/_analysis/physical_aware/${TAG}/${N_SCENES}x${N_CAND}_${H}x${W}x${T}"; LOG="${EXP}/record/log/${TAG}.log"
SCENES="${EXP}/record/scenes_${N_SCENES}.csv"; DATA="${ROOT}/datasets/PhysicsIQ"
NUM_GPUS="${NG}" detach_if_requested "${TAG}" "${LOG}"
echo "[${TAG}] $(date '+%F %T') stages='${STAGES}' scenes=${N_SCENES} N=${N_CAND} ${H}x${W}x${T} nfe=${NFE} batch=${BATCH} gpu=${GPU:-none} num_gpus=${NG} exp=${EXP}"
# 2. [Run]
take_locks() {   # 결과 폴더 하나에 실행 하나 + 쓰는 GPU 마다 lock
  [[ "${DRY_RUN}" == 1 ]] && return 0
  mkdir -p "${EXP}/record/log" "${ROOT}/workdir/online/_locks" || return 2
  exec 8> "${EXP}/record/.run.lock"; flock -n 8 || { echo "[${TAG}] 같은 결과 폴더에 다른 실행이 있음" >&2; return 2; }
  [[ "${NEED_GPU}" == 1 ]] || return 0
  local fd=9 g
  for g in "${_gl[@]}"; do eval "exec ${fd}> \"${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock\""; flock -n ${fd} || { echo "[${TAG}] GPU ${g} lock 을 다른 실행이 쥠" >&2; return 2; }; fd=$((fd + 1)); done
}
M="utils_local.physical_aware.physics_iq_best_of_n"
SSTATE="${EXP}/record/score_state.txt"   # 끝난 score 단계의 metric 목록과 상태 (ok·skip); table 이 확인
stage_scenes() { run_cmd "${PY}" -m ${M}.scenes --n_scenes "${N_SCENES}" --seed "${SCENE_SEED}" --out "${SCENES}"; }
stage_gen() { run_cmd "${PY}" -m ${M}.gen --scenes "${SCENES}" --exp "${EXP}" --data_root "${DATA}" --n_cand "${N_CAND}" --batch_size "${BATCH}" --H "${H}" --W "${W}" --T "${T}" \
    --nfe "${NFE}" --cpu_offload "${CPU_OFFLOAD}" --vae_tiling "${VAE_TILING}" --num_gpus "${NG}"; }
stage_eval() { run_cmd "${PY}" -m ${M}.official_eval --scenes "${SCENES}" --exp "${EXP}" --data_root "${DATA}" --n_cand "${N_CAND}" --num_workers "${EVAL_WORKERS}"; }
stage_score() {
  local m rc st=""
  [[ "${DRY_RUN}" == 1 ]] || rm -f "${SSTATE}" || return 2   # 끝까지 가야 다시 생김
  for m in ${SCORE_METRICS}; do
    run_cmd "${PY}" -m utils_local.physical_aware.detection_metric.score --metric "${m}" --list "${EXP}/record/cand_list.csv" --data_root "${EXP}/results/cand" \
      --out "${EXP}/record/scores" --batch_size "${SCORE_BATCH}" $([[ "${m}" == geo_* ]] && echo --preps direct) --num_gpus "${NG}"; rc=$?
    [[ ${rc} == 4 && "${m}" == geo_dinov3 ]] && { echo "[${TAG}] geo_dinov3 가중치 없음 (gated) → 건너뜀 (옛 csv 가 있어도 표에 안 씀)"; st+="${m} skip"$'\n'; continue; }
    [[ ${rc} == 0 ]] || return ${rc}
    st+="${m} ok"$'\n'
  done
  [[ "${DRY_RUN}" == 1 ]] || { printf '%s' "${st}" > "${SSTATE}.tmp" && mv "${SSTATE}.tmp" "${SSTATE}"; }
}
stage_table() { run_cmd "${PY}" -m ${M}.physics_iq_best_of_n --exp "${EXP}" --scenes "${SCENES}" --n_cand "${N_CAND}" --scores_dir "${EXP}/record/scores" --n_boot "${N_BOOT}" \
    --data_root "${DATA}" --score_state "${SSTATE}" --metrics "${SCORE_METRICS}"; }
take_locks || exit $?
rc=0; for s in ${STAGES}; do echo "[${TAG}] $(date '+%F %T') == ${s}"; "stage_${s}" || { rc=$?; break; }; done
echo "[Done] ${TAG} rc=${rc} → ${EXP}/results/physics_iq_best_of_n.md"; exit ${rc}
