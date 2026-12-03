#!/bin/bash
# =====================================================================================================
#  벤치마크별 평가 (학습 없음): VideoPhy 까지 끝난 method 마다 VideoPhy-2 · PhyGenBench 를 **자기 공식 prompt 로 영상을 따로 생성**해 평가한다.
#  run_bench_<model>.sh 가 BENCH_MODEL (wan|wan21) · FRONT_MODE (online|offline) 를 정하고 source. 끊기면 같은 명령 (끝난 video·점수는 건너뜀).
#  prompt 수: SMOKE=1 = 1 개 · online = 10 개 · offline = 공식 전체 (VideoPhy-2 590, PhyGenBench 160). PhyGenBench 는 GPT-4o 없는 공개 모델 경로.
#  결과: <method 폴더>/{results,record}/<setting>/, eval/physical_aware/<bench>/<setting>/  (setting = vp2_<N>_seed42_<HxWxT>, pgb<N>_seed42_<HxWxT>)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 TMPDIR="${TMPDIR:-${HOME}/tmp}"
DRY_RUN="${DRY_RUN:-0}"; SEED="${EVAL_SEED:-42}"; GEN_BATCH="${GEN_BATCH:-1}"; BENCH_BATCH="${BENCH_BATCH:-2}"
declare -F pick_python > /dev/null || source "${ROOT:?}/shells/others/_common.sh"
PY="${B_PYTHON:-$(pick_python)}"; PY_PV="$(pick_env_python "${PHYSVID_PYTHON:-}" physvid)"
CKO="${ROOT:?}/ckpt/original_ckpt"; A="${ROOT}/examples/assets/physical_aware"; REL="${CKO}/baselines/physvid/released"
case "${BENCH_MODEL:?}:${FRONT_MODE:?}" in
  wan:online)    CKPT=Wan2.2-TI2V-5B-Diffusers;  HH=256; WW=448;  TT=17;  NFE_D=20; OFFLOAD=1;;
  wan:offline)   CKPT=Wan2.2-TI2V-5B-Diffusers;  HH=704; WW=1280; TT=121; NFE_D=50; OFFLOAD=1;;
  wan21:online)  CKPT=Wan2.1-T2V-1.3B-Diffusers; HH=256; WW=448;  TT=81;  NFE_D=20; OFFLOAD=1;;
  wan21:offline) CKPT=Wan2.1-T2V-1.3B-Diffusers; HH=480; WW=832;  TT=81;  NFE_D=50; OFFLOAD=1;;
  cogvideox:online)  CKPT=CogVideoX-5b; HH=384; WW=576; TT=25; NFE_D=50; OFFLOAD=1;;
  cogvideox:offline) CKPT=CogVideoX-5b; HH=480; WW=720; TT=49; NFE_D=50; OFFLOAD=1;;
  *) echo "[bench] BENCH_MODEL·FRONT_MODE 가 맞지 않음" >&2; exit 2;;
esac
if [[ "${BENCH_MODEL}" == cogvideox ]]; then HH="${H:-${HH}}"; WW="${W:-${WW}}"; TT="${T:-${TT}}"; fi     # CogVideoX 는 학습·생성 크기가 같음
HH="${GEN_H:-${HH}}"; WW="${GEN_W:-${WW}}"; TT="${GEN_T:-${TT}}"       # 생성 크기를 바꿨으면 method shell 과 같은 값
BB_ARG=(); RANK_ARG=(--rank "${RANK:-16}"); GEN_COL2=caption
[[ "${BENCH_MODEL}" == wan21 ]] && BB_ARG=(--backbone wan21)
if [[ "${BENCH_MODEL}" == cogvideox ]]; then BB_ARG=(--backbone cogvideox); RANK_ARG=(--rank "${RANK:-128}" --lora_alpha "${ALPHA:-64}"); GEN_COL2=upsampled_caption; fi   # VideoREPA 공식: VideoPhy-2 는 긴 prompt 로 생성
if [[ "${SMOKE:-0}" == 1 ]]; then NFE="${NFE:-2}"; VP_SET=vp10first1; N2=1; NG=1; V2="${A}/videophy2/online10.csv"; PG="${A}/phygenbench/online10.csv"
else   # prompt 수는 EVAL_SET 을 따라감 (vp10·vpfirst10 = 10 개, vp344 = 공식 전체). BENCH_N2·BENCH_NG 로 따로 줄 수 있음
  NFE="${NFE:-${NFE_D}}"; VP_SET="$([[ "${FRONT_MODE}" == online ]] && echo vp10 || echo vp344)"; read -r N2 NG <<< "$(wd_bench_n "${EVAL_SET:-${VP_SET}}")"
  N2="${BENCH_N2:-${N2}}"; NG="${BENCH_NG:-${NG}}"
  V2="${A}/videophy2/full.csv"; PG="${A}/phygenbench/full.csv"; (( N2 <= 10 )) && V2="${A}/videophy2/online10.csv"; (( NG <= 10 )) && PG="${A}/phygenbench/online10.csv"
fi
VP_SET="${EVAL_SET:-${VP_SET}}"; RES="${HH}x${WW}x${TT}"; VP_SETTING="$(wd_setting "${VP_SET}" "${SEED}" 1 "${RES}")" || exit 2
[[ "${BENCH_MODEL}:${FRONT_MODE}" == cogvideox:offline && "${NFE}" != 50 ]] && VP_SETTING+="_s${NFE}"    # offline B16 은 공식 50 step 이 아니면 폴더 뒤에 붙임
run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@"; local rc=$?; [[ ${rc} == 0 ]] && return 0; [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[bench] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[bench] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
if [[ "${FRONT_MODE}" == offline ]]; then GPU_LOCK="${GPU_LOCK-}"; else GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"; fi
gpu() {   # GPU 단계: 남의 process 에 양보 (online) → lock → 명령
  if [[ "${DRY_RUN}" == 1 ]]; then run "$@"; return; fi
  ( if [[ "${FRONT_MODE}" == online ]]; then source "$(wd_shell check/gpu_yield.sh)" || exit 3; gpu_yield || exit 1; fi
    if [[ -n "${GPU_LOCK}" ]]; then exec 9>> "${GPU_LOCK}"; flock 9 || exit 1; fi; "$@" 9>&- ); local rc=$?
  [[ ${rc} == 0 ]] || { [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[bench] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[bench] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
}
PC=(env PYTHONPATH="${ROOT}" CUDA_VISIBLE_DEVICES= "${PY}" -m utils_local.physical_aware)
one_bench() {   # one_bench <method> <method 폴더> <lora> <bench> <setting> <asset csv> <N> <생성 글 열>
  local m="$1" md="$2" lora="$3" b="$4" s="$5" asset="$6" n="$7" col="$8" G
  [[ "${m}" == videorepa_released ]] && lora="${CKO}/baselines/videorepa/released/VideoREPA_5B/pytorch_lora_weights.safetensors"
  wd_set_dirs "${md}" "${s}" || exit 2; G="${RECORD_DIR}/gen"
  echo "[bench] ${m} · ${b} (${s})"
  run "${PC[@]}.bench_plan" prompts --asset "${asset}" --n "${n}" --out "${RECORD_DIR}" --gen_col "${col}"
  if [[ "${m}" == physvid ]]; then
    [[ "${TT}" == 81 ]] || { echo "[bench] PhysVid 는 81 frame 구조만 (지금 ${TT})" >&2; exit 2; }
    PV=(env PYTHONPATH="${ROOT}" "${PY_PV}" -m utils_local.physical_aware.physvid_gen)
    gpu "${PV[@]}" prompts --prompts "${RECORD_DIR}/prompts.csv" --vlm "${REL}/VideoLLaMA3-7B" --out "${G}" --seed "${SEED}"
    gpu "${PV[@]}" gen --prompts "${RECORD_DIR}/prompts.csv" --ckpt "${REL}/physvid.pt" --wan_root "${CKO}/ours" --out "${G}" --videos_dir "${RESULTS_DIR}" --seed "${SEED}" --batch_size "${GEN_BATCH}" --H "${HH}" --W "${WW}" --nfe "${NFE}"
  else
    gpu env PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}" -m utils_local.jepa_reward.gen --ckpt "${CKO}/ours/${CKPT}" "${BB_ARG[@]}" --prompts "${RECORD_DIR}/prompts.csv" \
        --limit_prompts 0 --n_seeds 1 --seed0 "${SEED}" --out "${G}" --videos_dir "${RESULTS_DIR}" --H "${HH}" --W "${WW}" --T "${TT}" --nfe "${NFE}" --batch_size "${GEN_BATCH}" "${RANK_ARG[@]}" --cpu_offload "${OFFLOAD}" ${lora:+--lora "${lora}"}
  fi
  run "${PC[@]}.physvid_gen" finish --out "${G}" --videos_dir "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" --eval_captions "${RECORD_DIR}/eval_captions.csv" --caption_period "$([[ "${b}" == videophy2 ]] && echo 1 || echo 0)"
  gpu env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physbench.physical_aware_eval --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" --target_dir "${md}" --setting "${s}" \
      --benches "${b}" --batch_size "${BENCH_BATCH}"
}
S2="$(wd_setting "vp2_${N2}" "${SEED}" 1 "${RES}")" || exit 2; SG="$(wd_setting "pgb${NG}" "${SEED}" 1 "${RES}")" || exit 2
ROWS="$("${PC[@]}.bench_plan" rows --root "${ROOT}" --ckpt "${CKPT}" --setting "${VP_SETTING}" --only "${ONLY:-}")" || exit 1
if [[ -z "${ROWS}" ]]; then
  echo "[bench] ${VP_SETTING} 의 VideoPhy 평가가 끝난 method 가 없음"; [[ "${DRY_RUN}" == 1 ]] && ROWS="$(printf 'baseline\t%s\t\n' "$(wd_method_dir "${CKPT}" baseline)")" || exit 3
fi
while IFS=$'\t' read -r m md lora; do
  [[ -n "${m}" ]] || continue
  case "${m}" in wmreward|vjs_guidance) echo "[bench] ${m} 은 전용 생성기가 있어 여기서 건너뜀"; continue;; esac
  one_bench "${m}" "${md}" "${lora}" videophy2 "${S2}" "${V2}" "${N2}" "${GEN_COL2}"
  one_bench "${m}" "${md}" "${lora}" phygenbench "${SG}" "${PG}" "${NG}" caption
done < <(printf '%s\n' "${ROWS}")
echo "[Done] bench_all ${CKPT} (${FRONT_MODE})"
