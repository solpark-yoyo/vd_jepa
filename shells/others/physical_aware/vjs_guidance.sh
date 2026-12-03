#!/bin/bash
# =====================================================================================================
#  vjs_guidance 몸통 (학습 없음): Wan2.2-TI2V-5B 원본 모델 추론 중 근사 VJS guidance → VideoPhy · VideoPhy-2 · PhyGenBench 평가.
#  vjs_guidance_wan22.sh 가 FRONT_MODE (online|offline) 를 정하고 _paths.sh 와 함께 source. 끊기면 같은 명령 (끝난 video·점수는 건너뜀).
#  벤치마크마다 자기 공식 prompt 로 영상을 따로 생성: prompt 준비 → 생성 (results 에 바로) → finish (captions) → 그 벤치마크만 평가.
#  크기·prompt 수: online = 256×448×17, NFE 20, 벤치마크마다 10 · offline = 704×1280×121, NFE 50, 344 / 590 / 160 · SMOKE=1 = 256×448×17, NFE 2, 벤치마크마다 1.
#  guidance 값 (환경변수): GUIDE=0.1 GSTART=0.2 GEND=0.8 GEVERY=1 TOPK=3 JT=8 JS=2 (offline JT=16 JS=6). 값이 바뀌면 다른 설정 폴더.
#  그 밖: EVAL_SEED=42 GEN_BATCH=1 BENCH_BATCH=2 OFFLOAD_TR (기본 1) DRY_RUN=1 (명령만 출력)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTHONHASHSEED=0 TMPDIR="${TMPDIR:-${HOME}/tmp}"

# 1. [Parser]
DRY_RUN="${DRY_RUN:-0}"; SMOKE="${SMOKE:-0}"; SEED="${EVAL_SEED:-42}"; GEN_BATCH="${GEN_BATCH:-1}"; BENCH_BATCH="${BENCH_BATCH:-2}"
CKPT=Wan2.2-TI2V-5B-Diffusers; CKO="${ROOT:?}/ckpt/original_ckpt"; A="${ROOT}/examples/assets/physical_aware"
declare -F pick_python > /dev/null || source "${ROOT:?}/shells/others/_common.sh"
PY="${B_PYTHON:-$(pick_python)}"
VP_OFFICIAL="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt"
if [[ "${SMOKE}" == 1 ]]; then
  HH=256; WW=448; TT=17; NFE=2; JT_D=8; JS_D=2; OFF_D=1
  VP_SET=vp10first1; VP_TXT="${A}/prompts_smoke1.txt"; N2=1; NG=1; V2="${A}/videophy2/online10.csv"; PG="${A}/phygenbench/online10.csv"
elif [[ "${FRONT_MODE:?}" == online ]]; then
  HH=256; WW=448; TT=17; NFE=20; JT_D=8; JS_D=2; OFF_D=1
  VP_SET=vp10; VP_TXT="${A}/prompts_vp10.txt"; N2=10; NG=10; V2="${A}/videophy2/online10.csv"; PG="${A}/phygenbench/online10.csv"
elif [[ "${FRONT_MODE}" == offline ]]; then
  HH=704; WW=1280; TT=121; NFE=50; JT_D=16; JS_D=6; OFF_D=1
  VP_SET=vp344; VP_TXT="${VP_OFFICIAL}"; N2=590; NG=160; V2="${A}/videophy2/full.csv"; PG="${A}/phygenbench/full.csv"
else
  echo "[vjs_guidance] FRONT_MODE 는 online 또는 offline: '${FRONT_MODE}'" >&2; exit 2
fi
GUIDE="${GUIDE:-0.1}"; GSTART="${GSTART:-0.2}"; GEND="${GEND:-0.8}"; GEVERY="${GEVERY:-1}"; TOPK="${TOPK:-3}"; JT="${JT:-${JT_D}}"; JS="${JS:-${JS_D}}"; OFFLOAD_TR="${OFFLOAD_TR:-${OFF_D}}"
RES="${HH}x${WW}x${TT}"
MD="$(wd_method_dir "${CKPT}" vjs_guidance "guide=${GUIDE}" "gstart=${GSTART}" "gend=${GEND}" "gevery=${GEVERY}" "topk=${TOPK}" "jT=${JT}" "js=${JS}")" || exit 2
if [[ -e "${MD}" ]]; then   # 결과 폴더가 workdir 밖을 가리키지 않게
  [[ "$(realpath "${MD}")/" == "$(realpath "${ROOT}/workdir")/"* && -z "$(find "${MD}" -type l -print -quit)" ]] || { echo "[vjs_guidance] 결과 폴더에 workdir 밖을 가리키는 경로·symlink 가 있음: ${MD}" >&2; exit 2; }
fi
SV="$(wd_setting "${VP_SET}" "${SEED}" 1 "${RES}")" || exit 2
S2="$(wd_setting "vp2_${N2}" "${SEED}" 1 "${RES}")" || exit 2
SG="$(wd_setting "pgb${NG}" "${SEED}" 1 "${RES}")" || exit 2

run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@"; local rc=$?; [[ ${rc} == 0 ]] && return 0; [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[vjs_guidance] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[vjs_guidance] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
if [[ "${FRONT_MODE}" == offline ]]; then GPU_LOCK="${GPU_LOCK-}"; else GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"; fi
gpu() {   # GPU 단계: 남의 process 에 양보 (online) → lock → 명령 (bench_all.sh 의 gpu 와 같음)
  if [[ "${DRY_RUN}" == 1 ]]; then run "$@"; return; fi
  ( if [[ "${FRONT_MODE}" == online ]]; then source "$(wd_shell check/gpu_yield.sh)" || exit 3; gpu_yield || exit 1; fi
    if [[ -n "${GPU_LOCK}" ]]; then mkdir -p "$(dirname "${GPU_LOCK}")"; exec 9>> "${GPU_LOCK}"; flock 9 || exit 1; fi; "$@" 9>&- ); local rc=$?
  [[ ${rc} == 0 ]] || { [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[vjs_guidance] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[vjs_guidance] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
}
PC=(env PYTHONPATH="${ROOT}" CUDA_VISIBLE_DEVICES= "${PY}" -m utils_local.physical_aware)

one_bench() {   # one_bench <bench> <setting> <prompt txt | 빈 값> <asset csv | 빈 값> <asset 에서 쓸 prompt 수>
  local b="$1" s="$2" txt="$3" asset="$4" n="$5" G P
  local -a EC=()
  wd_set_dirs "${MD}" "${s}" || exit 2; G="${RECORD_DIR}/gen"
  echo "[vjs_guidance] ${b} (${s})"
  if [[ -n "${asset}" ]]; then
    run "${PC[@]}.bench_plan" prompts --asset "${asset}" --n "${n}" --out "${RECORD_DIR}" --gen_col caption
    P="${RECORD_DIR}/prompts.csv"; EC=(--eval_captions "${RECORD_DIR}/eval_captions.csv")
  else
    P="${txt}"          # VideoPhy: bench_plan asset 이 없는 묶음 → txt 를 그대로 입력 (생성 글 = 평가 caption)
  fi
  gpu env PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}" -m utils_local.physical_aware.vjs_guidance_gen --ckpt "${CKO}/ours/${CKPT}" --vjepa "${CKO}/vjepa2-vitl-fpc64-256" \
      --prompts "${P}" --out "${G}" --videos_dir "${RESULTS_DIR}" --H "${HH}" --W "${WW}" --T "${TT}" --nfe "${NFE}" --seed0 "${SEED}" --n_seeds 1 --batch_size "${GEN_BATCH}" \
      --guide_scale "${GUIDE}" --guide_start "${GSTART}" --guide_end "${GEND}" --guide_every "${GEVERY}" --k "${TOPK}" --jepa_T "${JT}" --jepa_stride "${JS}" --offload_transformer "${OFFLOAD_TR}"
  run "${PC[@]}.physvid_gen" finish --out "${G}" --videos_dir "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" "${EC[@]}" --caption_period "$([[ "${b}" == videophy2 ]] && echo 1 || echo 0)"
  gpu env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physbench.physical_aware_eval --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" --target_dir "${MD}" --setting "${s}" \
      --benches "${b}" --batch_size "${BENCH_BATCH}"
}

# 2. [Run]
one_bench videophy "${SV}" "${VP_TXT}" "" 0
one_bench videophy2 "${S2}" "" "${V2}" "${N2}"
one_bench phygenbench "${SG}" "" "${PG}" "${NG}"
echo "[Done] vjs_guidance (${FRONT_MODE}, SMOKE=${SMOKE}) -> ${MD}"
