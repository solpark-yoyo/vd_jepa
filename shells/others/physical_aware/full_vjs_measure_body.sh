#!/bin/bash
# B1 몸통 (online·offline 공통; 값은 shells/<MODE>/physical_aware/_cfg.sh). full_vjs_measurable_intphys.sh 가 source.
#   IntPhys 2 metadata → 목록 csv (b1_list) → 위반 시점 coverage (b1_coverage, CPU, 짝 단위 이어 하기)
#   → video 마다 JEPA-SCORE (utils_local.jepa_score.measure: --batch_size BATCH 로 batch, 잰 video 는 건너뜀)
#   폴더: workdir/<MODE>/physical_aware/B1/{B1.json, B1_list_<SPLIT>.csv, B1_coverage_<SPLIT>_T=<T>_fps=<FPS>.csv,
#         B1_scores/<SPLIT>_T=<T>_fps=<FPS>/ (scores.jsonl, timing.csv, sv/, emb/, progress.json, b1_budget.json), log/B1.log}
#   NGPU>1: measure 를 NGPU 개 동시에 (k 번째 = CUDA_VISIBLE_DEVICES 의 k 번째 GPU, 없으면 GPU k; --shard_id k --num_shards NGPU)
#           → shard 마다 scores_s<k>of<NGPU>.jsonl·timing_…·progress_… . 이어 하기·개수 세기는 scores*.jsonl 전부를 읽음.
#           NGPU 가 없거나 1 이면 예전과 같은 measure 하나.
#   판정 (2026-11-17 Codex r1): 예 = 두 집합이 비지 않고 목록의 모든 video 에 유한 score. measure exit 3 (불완전) 이면 아니오·exit 3.
TODO_TITLE="물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline"; TODO_CRITERION="두 집합 모두 목록의 모든 video 에 유한 score 가 나옴"
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"; source "${COMMON_DIR}/_paths.sh" || { echo "Error: ${COMMON_DIR}/_paths.sh" >&2; exit 1; }
# 1. [Parser]
[[ -f "${IP2}/metadata.csv" || "${DRY_RUN}" == 1 ]] || die "IntPhys 2 없음: ${IP2}/metadata.csv (PS_DATA_ROOT 또는 IP2_ROOT)" 3
[[ -n "${MODEL_KEY:-}" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음 (MODEL_KEY=…)" 3
LIST="${B1_DIR}/B1_list_${SPLIT}.csv"
COV="${B1_DIR}/B1_coverage_${SPLIT}_T=${T}_fps=${FPS}.csv"
echo "[B1] (${MODE}) SPLIT=${SPLIT} LIMIT_SCENES=${LIMIT_SCENES:-0} N_SCENES=${N_SCENES:-0} N_VIDEOS=${N_VIDEOS:-0} T=${T} FPS=${FPS} BATCH=${BATCH} NGPU=${NGPU:-1} B1_MAX_HOURS=${B1_MAX_HOURS} YIELD_GPU=${YIELD_GPU}" | tee -a "${LOG}"
# 2. [Run]
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b1_list --meta "${IP2}/metadata.csv" --out "${LIST}" \
    --limit_scenes "${LIMIT_SCENES:-0}" --n_scenes "${N_SCENES:-0}" --seed "${SCENE_SEED:-0}" --n_videos "${N_VIDEOS:-0}" || die "목록 실패"
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b1_coverage --list "${LIST}" --data_root "${IP2}" --out "${COV}" \
    --T "${T}" --fps "${FPS}" || die "coverage 실패"
cd "${ORI_DIR}" || die "cd ${ORI_DIR}"
# GPU: 공용 서버면 (GPU_WAIT=1) 다른 compute process 가 없을 때까지 기다림, 측정 중에도 YIELD_GPU=1 이면 batch 사이에 양보 (exit 75)
if [[ "${GPU_WAIT:-0}" == 1 && "${DRY_RUN}" != 1 && "${DEVICE:-cuda}" != cpu ]]; then
  bash "$(wd_shell check/gpu_wait.sh)" || die "GPU 가 비지 않음 (gpu_wait)" 75
fi
# B1_MAX_HOURS: 이 측정 폴더에서 누적한 measure 시간 (b1_budget.json) 상한. 이어 하기 때는 남은 시간만 준다.
BUDGET="${B1_OUT}/b1_budget.json"; [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${B1_OUT}"
used=$("${PY}" -c "import json,sys;print(int(json.load(open(sys.argv[1])).get('used_s',0)))" "${BUDGET}" 2>/dev/null || echo 0)
left=$(awk -v h="${B1_MAX_HOURS}" -v u="${used}" 'BEGIN{printf "%d", h*3600-u}')
if [[ "${DRY_RUN}" != 1 && ${left} -le 0 ]]; then
  finish "중단" "{\"used_hours\": $(awk -v u="${used}" 'BEGIN{printf "%.2f", u/3600}')}" "B1 시간 상한 ${B1_MAX_HOURS} h 를 이미 씀 (${BUDGET}); B1_MAX_HOURS 를 늘리거나 N_SCENES 로 줄이기" "${BUDGET}"
  exit 124
fi
t0=$(date +%s); saved=0
NG="${NGPU:-1}"; [[ "${NG}" =~ ^[1-9][0-9]*$ ]] || die "NGPU 는 1 이상 정수: ${NG}" 2
[[ "${NG}" -gt 1 && "${DEVICE:-cuda}" == cpu ]] && die "NGPU>1 은 GPU 에서만 (DEVICE=cpu)" 2
GPU_N=$([[ "${DEVICE:-cuda}" == cpu ]] && echo 0 || echo "${NG}")
save_budget() {  # 이번 measure 시간을 누적에 더함 (정상 끝·시간 상한·INT/TERM 모두, 한 번만)
  [[ "${DRY_RUN}" == 1 || ${saved} == 1 ]] && return 0; saved=1
  "${PY}" -c "import json,sys;json.dump({'used_s': int(sys.argv[2]), 'max_hours': float(sys.argv[3]), 'device': sys.argv[4]}, open(sys.argv[1],'w'))" \
    "${BUDGET}" "$(( used + $(date +%s) - t0 ))" "${B1_MAX_HOURS}" "${DEVICE:-cuda}"
}
PIDS=()
term_measures() {  # NGPU>1 의 신호 처리: 뒤에서 도는 shard 의 timeout 에 TERM (timeout 이 measure 에 넘김 → progress 'stopped')
  local p c; for p in "$@"; do for c in $(pgrep -P "${p}"); do
    [[ "$(ps -o comm= -p "${c}")" == timeout ]] && kill -TERM "${c}" 2>/dev/null; term_measures "${c}"; done; done
}
trap '(( ${#PIDS[@]} )) && { term_measures "${PIDS[@]}"; wait; }; save_budget; finish "중단" "null" "신호를 받아 멈춤 (누적 시간 저장, 같은 명령으로 이어서)"; exit 130' INT TERM
measure() {  # measure [measure 추가 인자 …]
  run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "$@" timeout --signal=TERM "${left}" \
      ${NICE:+nice -n "${NICE}"} "${PY}" -m utils_local.jepa_score.measure --data_root "${IP2}" --list "${LIST}" \
      --model_key "${MODEL_KEY:-?}" --out "${B1_OUT}" --T "${T}" --fps "${FPS}" --window center --batch_size "${BATCH}" \
      --yield_gpu "${YIELD_GPU}" --device "${DEVICE:-cuda}" ${SHARD_ARGS}
}
if [[ "${NG}" == 1 ]]; then
  SHARD_ARGS=""; measure; rc=$?
else   # shard k → GPU k (CUDA_VISIBLE_DEVICES 가 있으면 그 목록의 k 번째)
  IFS=, read -r -a DEVS <<< "${CUDA_VISIBLE_DEVICES:-}"
  [[ ${#DEVS[@]} -eq 0 || ${#DEVS[@]} -ge ${NG} ]] || die "NGPU=${NG} 인데 CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES} 는 ${#DEVS[@]} 개" 2
  for (( k = 0; k < NG; k++ )); do
    SHARD_ARGS="--shard_id ${k} --num_shards ${NG}"
    measure CUDA_VISIBLE_DEVICES="${DEVS[k]:-${k}}" & PIDS+=($!)
  done
  rc=0
  for p in "${PIDS[@]}"; do wait "${p}"; r=$?; [[ ${rc} == 0 ]] && rc=${r}; done   # rc = 처음 나온 0 아닌 값 (shard 순)
  PIDS=()
fi
save_budget
mh=$("${PY}" -c "import json,sys;print(round(json.load(open(sys.argv[1]))['used_s']/3600,3))" "${BUDGET}" 2>/dev/null || echo null)
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
read -r npos nneg nlist <<< "$("${PY}" - "${LIST}" "${B1_OUT}" <<'PY'
import csv, glob, json, math, os, sys
lab = {r["video"]: r["label"] for r in csv.DictReader(open(sys.argv[1]))}
ok = set()
for f in sorted(glob.glob(os.path.join(sys.argv[2], "scores*.jsonl"))):  # 모든 shard
    for l in open(f):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue  # 끊긴 마지막 줄
        if r.get("score") is not None and math.isfinite(r["score"]):
            ok.add(r["id"])
print(sum(lab.get(i) == "1" for i in ok), sum(lab.get(i) == "0" for i in ok), len(lab))
PY
)"
crit="{\"scored_possible\": ${npos:-0}, \"scored_impossible\": ${nneg:-0}, \"listed\": ${nlist:-0}, \"measure_hours_total\": ${mh}}"
if [[ ${rc} == 124 ]]; then
  finish "중단" "${crit}" "시간 상한 B1_MAX_HOURS=${B1_MAX_HOURS} h 도달: score 타당 ${npos} · 위반 ${nneg} / 목록 ${nlist} (같은 명령으로 이어서)" "${LIST}" "${COV}" "${B1_OUT}"
  exit 124
fi
if [[ ${rc} == 75 ]]; then
  finish "중단" "${crit}" "다른 GPU 작업에 양보 (또는 RAM 부족): score 타당 ${npos} · 위반 ${nneg} / 목록 ${nlist} (나중에 같은 명령으로 이어서)" "${LIST}" "${COV}" "${B1_OUT}"
  exit 75
fi
if [[ ${rc} == 143 || ${rc} == 130 ]]; then   # measure 만 kill·Ctrl-C 로 멈춤: 잰 video 는 남음
  finish "중단" "${crit}" "measure 가 신호로 멈춤 (rc=${rc}): score 타당 ${npos} · 위반 ${nneg} / 목록 ${nlist} (같은 명령으로 이어서)" "${LIST}" "${COV}" "${B1_OUT}"
  exit 130
fi
[[ ${rc} == 0 || ${rc} == 3 ]] || die "measure 실패 rc=${rc} (다시 실행하면 잰 video 는 건너뛰고 이어서)" "${rc}"
nmiss=$(( ${nlist:-0} - ${npos:-0} - ${nneg:-0} ))
v=$([[ ${npos:-0} -gt 0 && ${nneg:-0} -gt 0 && ${nmiss} == 0 ]] && echo 예 || echo 아니오)
finish "${v}" "${crit}" "유한 score 가 나온 video 타당 ${npos} · 위반 ${nneg} / 목록 ${nlist} (없음 ${nmiss}$([[ ${rc} == 3 ]] && echo ', measure 불완전: 같은 명령으로 다시 시도'))" \
       "${LIST}" "${COV}" "${B1_OUT}"
[[ ${rc} == 3 ]] && exit 3   # 불완전 (measure 가 목록을 다 돌았지만 유한하지 않은 score 가 남음)
exit 0
