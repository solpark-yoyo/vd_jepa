#!/bin/bash
# MOTIVE·VoE data 선택 비교 — VBench 6 차원 (MOTIVE Table 1) 을 이미 생성된 arm 영상에 (재생성 없음) — [motive] vbench (2026-11-30)
# =====================================================================================================
# Exp:       arm 9 개 (base, full FT, random, motion mag, V-JEPA feat, WMReward, MOTIVE w/o MM, MOTIVE, ours (VoE surprise)) 의 평가 영상
#            (results/<setting>/*.mp4, 50 개, 352×640×81 16 fps) 을 VBench 공식 code (baselines/VBench @ fd18b3d, custom_input) 로 채점:
#            subject_consistency, background_consistency, motion_smoothness, dynamic_degree, aesthetic_quality, imaging_quality.
# 목적:      MOTIVE 논문 Table 1 과 같은 6 차원으로 arm 을 비교 (특히 Dynamic degree — 움직임을 줄여 물리가 좋아 보이는지).
# 판정 기준: 표만 (판정 줄 없음). 본 표 = 숫자만 (%, 열마다 최고 굵게), 아래 별도 표에 영상 bootstrap 95% CI (10000 회, seed 0)·base 대비 짝 Δ.
#            해석 주의: MOTIVE 는 자체 motion prompt 50 개, 우리는 VideoPhy 앞 50 prompt 영상 → 논문 수치와 직접 비교하지 않음.
# 공통 조건: base 를 뺀 arm 의 data key·FT 설정·frac 이 모두 같아야 함 (full_ft 의 frac 없음만 허용; 다르면 멈춤). 표 캡션의 K/N·FT·prompt 는
#            selection.json·conf.json·videophy.txt 로 확인한 값 (못 하면 unverified).
# 선행:      arm 의 gen 이 끝나 있어야 함 (record/<setting>/captions.csv + 영상 전부; run_check gen_ready). 아직이면 그 arm 은 eval·표 모두에서 빠짐 ('–').
#            평가 목록 = captions.csv (manifest) 의 영상만 (폴더와 다르면 vbench_eval 이 멈춤). 표는 짝 = 영상 이름 + caption, 같은 평가 조건만.
#            가중치 ckpt/original_ckpt/evaluator/vbench/{dino,clip,amt,aesthetic,pyiqa,raft}/ (목록·URL: python -m utils_local.motive.vbench_eval --check_weights;
#            없으면 vbench_eval 이 받지 않고 멈춤). pip: clip (openai-clip), pyiqa, omegaconf → 전용 env vbench (VBENCH_PY; vd env 에는 없음).
#            dynamic_degree 는 motive.dynamic_degree 의 영상 record (같은 VBench DynamicDegree·같은 RAFT·같은 영상 sha) 가 있으면 다시 씀 (DD_REUSE=1; 표에 출처).
# Run:       bash shells/online/exp_main/data_curation/vbench_all_arms.sh            (기본 GPU=2,3 NUM_GPUS=2; 끝난 영상·차원은 건너뜀 = 같은 명령으로 이어서)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   표만: STAGES=table …   arm 고르기: ARMS="base motive voe_surprise" …
#            arm 폴더를 직접: ARM_DIR_<arm>=<…/seed=0> (찾은 폴더가 둘 이상이면 멈춤)
# Env:       GPU=2|3|2,3 (이 서버는 GPU 2·3 만), NUM_GPUS (≤ GPU 수), CONFIG (기본 a6000_12h; arm 폴더의 cfg=<CONFIG>; official = cfg=official_704x1280x121_24fps), SEED (FT seed, 기본 0),
#            SETTING (기본 vpfirst50_seed0_352x640x81_fps16_nfe50), DIMS (쉼표, 기본 6 개), N_BOOT (10000), DD_REUSE (1), STAGES ("eval table"),
#            CKPT_ROOT (ckpt/original_ckpt/evaluator/vbench), IQ_MODE (imaging_quality_preprocessing_mode, 기본 longer = VBench evaluate.py 기본), BATCH (vbench_eval --batch_size, 기본 1),
#            SHARE_GPU_LOCK=1 (lock workdir/online/_locks/a6000_gpu<n>.lock 을 잡지 않음).
#            VBENCH_PY (기본 ~/miniconda3/envs/vbench/bin/python = vd clone + openai-clip·pyiqa·omegaconf; research_log/motive_261129/VBENCH_ENV.md):
#            vbench_eval·vbench_table 를 이 python 으로. run_check gen_ready 만 PY (conda env vd).
# 출력:      <arm 폴더>/eval/vbench/<setting>/iq=<IQ_MODE>[/dims=<hash8> (DIMS 가 6 개 기본이 아닐 때)]/{vbench_per_video.jsonl, vbench.json, vbench_eval_results.json}, <arm 폴더>/record/<setting>/vbench/<dim>.jsonl,
#            표 workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_tables/<setting>/vbench_<hash>/vbench_table.{md,tex,json} (MOTIVE Table 1 꼴 본 표 +
#            그 아래 95% CI 표·Δ vs Base 표), vbench_delta.json
#            (hash = arm 목록·각 arm 폴더·DIMS·N_BOOT·IQ_MODE).
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
# 1. [Parser]
ORIG_ARGS=("$@")
(( $# == 0 )) || { echo "[vbench] 인자 없음 (설정은 env): $*" >&2; exit 2; }
ALL_ARMS="base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise"
OK_ARMS="${ALL_ARMS} voe_ftwin wmreward_ftwin vjepa_feat_ftwin"   # ARMS 로 줄 수 있는 arm (기본은 위 9 개 그대로)
ARMS="${ARMS:-${ALL_ARMS}}"; STAGES="${STAGES:-eval table}"; CONFIG="${CONFIG:-a6000_12h}"; [[ "${CONFIG}" == official ]] && CONFIG=official_704x1280x121_24fps; SEED="${SEED:-0}"
SETTING="${SETTING:-vpfirst50_seed0_352x640x81_fps16_nfe50}"; N_BOOT="${N_BOOT:-10000}"; BATCH="${BATCH:-1}"; DD_REUSE="${DD_REUSE:-1}"; IQ_MODE="${IQ_MODE:-longer}"
DIMS="${DIMS:-subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality}"
GPU="${GPU:-2,3}"; NUM_GPUS="${NUM_GPUS:-2}"
for arm in ${ARMS}; do [[ " ${OK_ARMS} " == *" ${arm} "* ]] || { echo "[vbench] 모르는 arm: ${arm} (${OK_ARMS})" >&2; exit 2; }; done
for st in ${STAGES}; do [[ "${st}" == eval || "${st}" == table ]] || { echo "[vbench] STAGES 는 eval·table: ${st}" >&2; exit 2; }; done
[[ "${GPU}" =~ ^[23](,[23])?$ && "${GPU}" != 2,2 && "${GPU}" != 3,3 ]] || { echo "[vbench] GPU=2 또는 3 (또는 2,3; 이 서버는 GPU 2·3 만)" >&2; exit 2; }
[[ "${NUM_GPUS}" =~ ^[1-9]$ ]] && (( NUM_GPUS <= $(tr ',' '\n' <<< "${GPU}" | wc -l) )) || { echo "[vbench] NUM_GPUS ${NUM_GPUS} > GPU (${GPU})" >&2; exit 2; }
[[ "${N_BOOT}" =~ ^[1-9][0-9]*$ && "${BATCH}" =~ ^[1-9][0-9]*$ && "${SEED}" =~ ^[0-9]+$ ]] || { echo "[vbench] N_BOOT·BATCH·SEED 는 정수" >&2; exit 2; }
case "${IQ_MODE}" in longer|shorter|shorter_centercrop|None) ;; *) echo "[vbench] IQ_MODE 는 longer|shorter|shorter_centercrop|None" >&2; exit 2;; esac
[[ "${DD_REUSE}" == 0 || "${DD_REUSE}" == 1 ]] || { echo "[vbench] DD_REUSE 는 0|1" >&2; exit 2; }
[[ "${SETTING}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ ]] || { echo "[vbench] SETTING 이름이 이상함: ${SETTING}" >&2; exit 2; }
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0 CUDA_VISIBLE_DEVICES="${GPU}"; unset SHARD_ID NUM_SHARDS
WD_MODE=online; export WD_MODE
source "${ROOT}/shells/others/_paths.sh" || exit 2
MW="$(_wd_base)/Wan2.2-TI2V-5B-Diffusers/motive"
CKPT_ROOT="${CKPT_ROOT:-${ROOT}/ckpt/original_ckpt/evaluator/vbench}"
VBENCH_PY="${VBENCH_PY:-${HOME}/miniconda3/envs/vbench/bin/python}"
[[ -x "${VBENCH_PY}" || "${DRY_RUN}" == 1 ]] || { echo "[vbench] VBENCH_PY 없음: ${VBENCH_PY} (research_log/motive_261129/VBENCH_ENV.md)" >&2; exit 2; }
RUN_ID="vbench_$(echo ${ARMS} | tr ' ' '+')"; LOG="${MW}/_runs/${RUN_ID}/record/log/run_$(echo ${STAGES} | tr ' ' '+').log"
detach_if_requested "motive_${RUN_ID}" "${LOG}" "${ORIG_ARGS[@]}"
echo "[vbench] $(date '+%F %T') py=${VBENCH_PY} arms='${ARMS}' stages='${STAGES}' gpu=${GPU} num_gpus=${NUM_GPUS} cfg=${CONFIG} seed=${SEED} setting=${SETTING} dims=${DIMS}"
# arm 폴더 찾기: base = MW/base, 다른 arm = MW/<arm>/…/cfg=<CONFIG>/…/seed=<SEED> 중 results/<SETTING> 이 있는 것 (ARM_DIR_<arm> 이 있으면 그것)
adir() {
  local v="ARM_DIR_$1"; [[ -n "${!v:-}" ]] && { echo "${!v}"; return 0; }
  if [[ "$1" == base ]]; then [[ -d "${MW}/base/results/${SETTING}" ]] && echo "${MW}/base"; return 0; fi
  [[ -d "${MW}/$1" ]] || return 0
  local found; found="$(find "${MW}/$1" -type d -path "*/cfg=${CONFIG}/*" -path "*/seed=${SEED}/results/${SETTING}" 2>/dev/null | sed "s#/results/${SETTING}\$##" | sort)"
  if (( $(grep -c . <<< "${found}") > 1 )); then
    echo "[vbench] $1: arm 폴더가 둘 이상 → ARM_DIR_$1=<폴더> 로 고를 것:" >&2; echo "${found}" >&2; return 3
  fi
  echo "${found}"
}
declare -A DIR
for arm in ${ARMS}; do
  d="$(adir "${arm}")" || exit 2
  if [[ -z "${d}" ]]; then echo "[vbench] ${arm}: 영상 폴더 없음 (results/${SETTING}) → 표에 '–'"; continue; fi
  # 생성이 끝난 arm 만 (captions.csv + 영상 전부; run_check gen_ready). 아니면 eval·표 모두에서 뺌 (Codex r1: 옛 점수가 표에 들어가지 않게)
  if [[ "${DRY_RUN}" != 1 ]] && ! "${PY}" -m utils_local.motive.run_check gen_ready --captions "${d}/record/${SETTING}/captions.csv" --videos "${d}/results/${SETTING}"; then
    echo "[vbench] ${arm}: 생성이 아직 끝나지 않음 → eval·표에서 뺌 ('–')"; continue
  fi
  DIR[${arm}]="${d}"; echo "[vbench] ${arm}: ${d#"${MW}"/}"
done
# 공통 조건 (Codex r2): base 를 뺀 arm 들의 data key (cfg…/fps=…)·FT key (ft=…/seed 앞)·frac 이 모두 같아야 함 (full_ft 는 frac 없음 = 의도된 차이)
KEYS=""
for arm in "${!DIR[@]}"; do
  [[ "${arm}" == base ]] && continue
  rel="${DIR[${arm}]#"${MW}/${arm}/"}"
  dk="$(sed -nE 's#^(.*/fps=[0-9]+(/min=[^/]+)?(/sel=[^/]+)?)/.*#\1#p' <<< "${rel}")"; fk="$(sed -nE 's#.*/(ft=[^/]+/.*)/seed=[0-9]+$#\1#p' <<< "${rel}")"
  fr="$(grep -oE '(^|/)frac=[^/]+' <<< "${rel}" | tr -d /)"; [[ "${arm}" == full_ft ]] && fr="(full)"
  KEYS+="${arm}|${dk}|${fk}|${fr}"$'\n'
done
if [[ -n "${KEYS}" ]]; then
  for i in 2 3; do
    nu="$(cut -d'|' -f${i} <<< "${KEYS%$'\n'}" | sort -u | wc -l)"
    (( nu == 1 )) || { echo "[vbench] arm 사이 $([[ $i == 2 ]] && echo 'data key' || echo 'FT 설정') 이 다름 → 같은 표에 넣지 않음:" >&2; echo "${KEYS}" >&2; exit 2; }
  done
  nu="$(cut -d'|' -f4 <<< "${KEYS%$'\n'}" | grep -v '^(full)$' | sort -u | wc -l)"
  (( nu <= 1 )) || { echo "[vbench] arm 사이 frac 이 다름:" >&2; echo "${KEYS}" >&2; exit 2; }
  echo "[vbench] 공통 조건: $(head -1 <<< "${KEYS}" | cut -d'|' -f2-4 | tr '|' ' ')"
fi
EV="eval/vbench/${SETTING}/iq=${IQ_MODE}"   # 평가 조건 (imaging 전처리) 마다 출력 폴더 (record 는 조건 지문으로 나뉨; Codex r1)
DIMS6="subject_consistency,background_consistency,motion_smoothness,dynamic_degree,aesthetic_quality,imaging_quality"
[[ "${DIMS}" == "${DIMS6}" ]] || EV+="/dims=$(echo -n "${DIMS}" | sha256sum | cut -c1-8)"   # 차원 묶음이 다르면 다른 폴더 (기본 6 차원은 그대로; Codex r2)
# 2. [Run]
if [[ " ${STAGES} " == *" eval "* ]]; then
  if [[ "${DRY_RUN}" != 1 && "${SHARE_GPU_LOCK:-0}" != 1 ]]; then
    mkdir -p "${ROOT}/workdir/online/_locks"
    for g in ${GPU//,/ }; do
      exec {LFD}> "${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock"
      flock -n "${LFD}" || { echo "[vbench] GPU ${g} lock 을 다른 실행이 쥠 (같이 돌리려면 SHARE_GPU_LOCK=1)" >&2; exit 2; }
    done
  fi
  CUDA_VISIBLE_DEVICES= "${VBENCH_PY}" -m utils_local.motive.vbench_eval --check_weights --dims "${DIMS}" --ckpt_root "${CKPT_ROOT}" \
    || { echo "[vbench] 가중치가 모자람 → eval 은 멈춤 (받기는 사용자 확인 뒤; 목록 위)" >&2; [[ "${DRY_RUN}" == 1 ]] || exit 2; }
  (( ${#DIR[@]} )) || { echo "[vbench] 평가할 arm 이 없음 (생성이 끝난 arm 폴더를 찾지 못함)" >&2; [[ "${DRY_RUN}" == 1 ]] || exit 2; }
  for arm in ${ARMS}; do
    M="${DIR[${arm}]:-}"; [[ -n "${M}" ]] || continue
    DDX=(); [[ "${DD_REUSE}" == 1 ]] && DDX=(--dd_record "${M}/record/${SETTING}/dynamic_degree")
    run_cmd "${VBENCH_PY}" -m utils_local.motive.vbench_eval --videos "${M}/results/${SETTING}" --captions "${M}/record/${SETTING}/captions.csv" \
      --out "${M}/${EV}" --batch_size "${BATCH}" --record "${M}/record/${SETTING}/vbench" --dims "${DIMS}" --ckpt_root "${CKPT_ROOT}" --imaging_quality_preprocessing_mode "${IQ_MODE}" \
      --num_gpus "${NUM_GPUS}" --device cuda "${DDX[@]}" || exit $?
  done
fi
if [[ " ${STAGES} " == *" table "* ]]; then
  TA=(); TK=""
  for arm in ${ARMS}; do
    M="${DIR[${arm}]:-}"; [[ -n "${M}" ]] || continue
    J="${M}/${EV}/vbench_per_video.jsonl"
    if [[ "${DRY_RUN}" != 1 && ! -f "${J}" ]]; then echo "[vbench] ${arm}: VBench 결과 없음 → 표에 '–'"; continue; fi
    TA+=(--arm "${arm}=${J}" --arm_dir "${arm}=${M}"); TK+="${arm}=${M#"${MW}"/};"
  done
  [[ -n "${DIR[base]:-}" ]] || { echo "[vbench] base 영상이 없어 표를 만들 수 없음" >&2; exit 2; }
  TH="$(echo -n "${TK}|${DIMS}|${N_BOOT}|iq=${IQ_MODE}" | sha256sum | cut -c1-10)"
  RES_CAP="$(sed -nE 's/.*_([0-9]+)x([0-9]+)x([0-9]+)_.*/\1×\2×\3/p' <<< "${SETTING}")"
  TD="${MW}/_tables/${SETTING}/vbench_${TH}"
  run_cmd "${VBENCH_PY}" -m utils_local.motive.vbench_table "${TA[@]}" --base base --dims "${DIMS}" --n_boot "${N_BOOT}" --seed 0 \
    --res_caption "${RES_CAP:-unverified}" --prompts "$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt" --out_dir "${TD}" || exit $?
fi
echo "[Done] vbench_all_arms $(date '+%F %T')"
