#!/bin/bash
# =====================================================================================================
#  PhysVid 공개 ckpt 한 행 (학습 없음): 구간 prompt (VLM) → 영상 생성 (results 에 바로) → VideoPhy (VideoPhy-2·PhyGenBench 는 extra_benches_wan21.sh 가 자기 prompt 로). physvid_wan21.sh 가 FRONT_MODE 를 정하고 source.
#  env: 생성 = PHYSVID_PYTHON > conda env physvid > image python, 평가 = B_PYTHON > image python > conda env vd. GPU 단계마다 gpu_yield + flock (남의 GPU process 우선).
#  입력: ckpt/original_ckpt/baselines/physvid/released/{physvid.pt, VideoLLaMA3-7B}, ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B
#  끊기면 같은 명령: 끝난 prompt·video 는 건너뜀.
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 TMPDIR="${TMPDIR:-${HOME}/tmp}"
DRY_RUN="${DRY_RUN:-0}"; TODO_ID=physvid; CKPT=Wan2.1-T2V-1.3B-Diffusers
declare -F pick_python > /dev/null || source "${ROOT:?}/shells/others/_common.sh"
PY_GEN="$(pick_env_python "${PHYSVID_PYTHON:-}" physvid)"; PY_EVAL="${B_PYTHON:-$(pick_python)}"
CKO="${ROOT:?}/ckpt/original_ckpt"; REL="${CKO}/baselines/physvid/released"; VLM="${REL}/VideoLLaMA3-7B"; PT="${REL}/physvid.pt"; WAN_ROOT="${CKO}/ours"
VP1="${CKO}/evaluator/phyeval/videocon_physics"
[[ "${SMOKE:-0}" == 1 ]] && source "$(wd_shell common/physical_aware/_smoke_env.sh)"
EVAL_SET="${EVAL_SET:-$([[ "${FRONT_MODE:?}" == online ]] && echo vp10 || echo vp344)}"; EVAL_SEED="${EVAL_SEED:-42}"; GEN_BATCH="${GEN_BATCH:-1}"; VP_BATCH="${VP_BATCH:-4}"
if [[ "${FRONT_MODE}" == online ]]; then GEN_H="${GEN_H:-256}"; GEN_W="${GEN_W:-448}"; NFE="${NFE:-20}"; else GEN_H="${GEN_H:-480}"; GEN_W="${GEN_W:-832}"; NFE="${NFE:-50}"; fi   # method 들과 같은 값 (_wan21_env.sh)
case "${EVAL_SET}" in
  vp10) EP="${ROOT}/examples/assets/physical_aware/prompts_vp10.txt";;
  vp10first1) EP="${ROOT}/examples/assets/physical_aware/prompts_smoke1.txt";;
  vp344|vpfirst[1-9]*) EP="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt";;
  *) echo "[physvid] EVAL_SET 은 vp10 · vp10first1 · vp344 · vpfirst<N>: ${EVAL_SET}" >&2; exit 2;;
esac
[[ "${GEN_T:-81}" == 81 ]] || { echo "[physvid] PhysVid 는 81 frame 구조만 (GEN_T=${GEN_T})" >&2; exit 2; }
SETTING="$(wd_setting "${EVAL_SET}" "${EVAL_SEED}" 1 "${GEN_H}x${GEN_W}x81")" || exit 2
MD="$(wd_method_dir "${CKPT}" physvid)" || exit 2; wd_set_dirs "${MD}" "${SETTING}" || exit 2
G="${RECORD_DIR}/gen"; RUN_DIR="$(wd_run "${CKPT}" physvid)" || exit 2; if [[ "${FRONT_MODE}" == offline ]]; then GPU_LOCK="${GPU_LOCK-}"; else GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"; fi
echo "[physvid] (${FRONT_MODE}) ${EVAL_SET} seed ${EVAL_SEED} → ${MD#"${ROOT}"/} (setting ${SETTING})"
for f in "${PY_GEN}" "${PT}" "${REL}/SOURCE.json" "${VLM}/SOURCE.json" "${WAN_ROOT}/Wan2.1-T2V-1.3B/config.json" "${EP}" "${VP1}/config.json"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || { echo "[physvid] 입력 없음: ${f}" >&2; exit 3; }
done
run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@"; local rc=$?; [[ ${rc} == 0 ]] && return 0; [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[physvid] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[physvid] 실패 (exit ${rc}): $1" >&2; exit "${rc}"; }
gpu() {   # 남의 GPU process 에 양보한 뒤 lock 을 쥐고 실행
  if [[ "${DRY_RUN}" == 1 ]]; then run "$@"; return; fi
  ( source "$(wd_shell check/gpu_yield.sh)" || exit 3; [[ "${FRONT_MODE}" == online ]] && { gpu_yield || exit 1; }
    if [[ -n "${GPU_LOCK}" ]]; then exec 9>> "${GPU_LOCK}"; flock 9 || exit 1; fi; "$@" 9>&- ); local rc=$?
  [[ ${rc} == 0 ]] || { [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[physvid] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[physvid] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
}
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${G}" "${RUN_DIR}/eval" "${RUN_DIR}/record/log"
if [[ "${EVAL_SET}" == vpfirst* ]]; then   # 앞 N 개 prompt (gen.py 와 같은 줄 고르기)
  EPF="${RECORD_DIR}/prompts_${EVAL_SET}.txt"
  if [[ "${DRY_RUN}" != 1 ]]; then
    awk -v n="${EVAL_SET#vpfirst}" '{ s = $0; gsub(/^[[:space:]]+|[[:space:]]+$/, "", s) } s == "" || substr(s, 1, 1) == "#" { next } { print; if (++c >= n) exit }' "${EP}" > "${EPF}.tmp" && mv "${EPF}.tmp" "${EPF}" || exit 1   # 파이프 없이 (pipefail·SIGPIPE)
    [[ "$(wc -l < "${EPF}")" == "${EVAL_SET#vpfirst}" ]] || { echo "[physvid] ${EP} 의 prompt 가 ${EVAL_SET#vpfirst} 개보다 적음" >&2; exit 2; }
  fi
  EP="${EPF}"
fi
GEN=(env PYTHONPATH="${ROOT}" "${PY_GEN}" -m utils_local.physical_aware.physvid_gen)
EVAL=(env PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY_EVAL}" -m utils_local.physbench.videophy_eval)
gpu "${GEN[@]}" prompts --prompts "${EP}" --vlm "${VLM}" --out "${G}" --seed "${EVAL_SEED}"
gpu "${GEN[@]}" gen --prompts "${EP}" --ckpt "${PT}" --wan_root "${WAN_ROOT}" --out "${G}" --videos_dir "${RESULTS_DIR}" --seed "${EVAL_SEED}" --batch_size "${GEN_BATCH}" --H "${GEN_H}" --W "${GEN_W}" --nfe "${NFE}"
run "${GEN[@]}" finish --out "${G}" --videos_dir "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv"
gpu "${EVAL[@]}" --bench videophy --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${VP_BATCH}"
[[ "${DRY_RUN}" == 1 ]] || printf '{"todo": "physvid", "verdict": "완료", "setting": "%s", "time": "%s"}\n' "${SETTING}" "$(date -u +%FT%TZ)" > "${RUN_DIR}/eval/physvid.json"
echo "[Done] physvid ${SETTING}"
