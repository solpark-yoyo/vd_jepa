#!/bin/bash
# MOTIVE·random 등이 고른 학습 DB (clip 100 개) 자체를 VideoPhy·VideoPhy-2 로 채점 — [motive] DB 평가 (2026-12-02; 기록 research_log/motive_261129/DB_EVAL_261202.md)
# =====================================================================================================
# Exp:       a6000_12h 본 실행에서 random arm 의 FT 결과가 MOTIVE 보다 높게 나온 까닭을 data 쪽에서 봄: arm 이 고른 학습 clip 자체의 물리 타당성
#            (VideoPhy SA·PC, VideoPhy-2 SA·PC) 과 움직임·caption 성질 (flow 크기, OpenVid motion·aesthetic score, 물리 keyword 비율) 을 비교.
# 목적:      clip = FT 와 같은 전처리 (CLIP_MODE=ft: clip 시작부터 81 frame @16 fps, 352×640 — FT latent 와 같은 구간) 또는 원본 (CLIP_MODE=orig),
#            caption = OpenVid caption. ARMS 의 id 합집합을 한 번 채점하고 arm 별로 골라 표 (ARMS 에 pool 을 넣으면 pool 1,000 전체 = 모든 arm 의 상위 집합).
# 판정 기준: 진단용 (판정 없음). 표는 arm 마다 비율과 CI, 그리고 motive − random 등의 차이와 그 95% CI (합집합 clip 재표집) ·
#            차집합 기준 permutation p 만 보고함 (CI 로 본 차이; FT 결과와의 인과 결론은 내리지 않음).
# 선행:      motive_body.sh 의 lists·latents valid·flow·select 가 끝난 a6000_12h data key (arm 의 record/selection/selected.csv),
#            datasets/openvid/motive_root (OPENVID_ROOT), evaluator/phyeval/{videocon_physics,videophy_2_auto}.
# Run:       GPU=2 bash shells/online/exp_main/data_curation/db_eval_videophy.sh                (기본 ARMS="motive random", 끊기면 같은 명령으로 이어서)
#            전체 pool 한 번 (모든 arm 표): ARMS="pool motive random motion_magnitude motive_wo_motion_mask voe_surprise wmreward vjepa_feat" GPU=2,3 NUM_GPUS=2 bash …
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: DB_STAGES="clips vp vp2 table" (기본) …   원본으로: CLIP_MODE=orig …
# Env:       A6000, GPU 2·3 만 (GPU=2|3|2,3, NUM_GPUS ≤ GPU 수), YIELD_GPU=0 GPU_WAIT=0, GPU 마다 lock workdir/online/_locks/a6000_gpu<n>.lock
#            (SHARE_GPU_LOCK=1 = 공유 실행). CONFIG=a6000_12h (기본; arm 폴더·data key 는 motive_body.sh 가 DRY_RUN 으로 찍는 db 명령에서 읽음),
#            OPENVID_ROOT (기본 datasets/openvid/motive_root), CLIP_BATCH (clip 만들기 thread, 8), VP_BATCH (4), N_BOOT·N_PERM (10000),
#            FLOW_MODE (pair; 보조 표의 flow 폴더). clip 의 H·W·T·fps = data key 의 res·fps (a6000_12h = 352×640×81 @16). 인자: --num_gpus N.
#            표: 전체 선택 DB 의 비율 차이 (주; CI = 합집합 clip 재표집, p = 차집합 기준 permutation) + 차집합끼리 평균 차이 (보조); 점수 기록 지문 (clip·caption·평가기) 이 지금과 다르면 멈춤; 파일 이름에 선택·분석 설정 hash.
#            arm 을 늘릴 때: captions(.csv·_vp2.csv) 는 옛 줄 순서를 지키고 새 clip 을 뒤에 붙임 → VP_BATCH 가 처음과 같고 옛 줄 수가 그 배수면 새 clip 만 채점.
#            남은 문제: 공식 VideoPhy-2 inference.py 는 영상을 하나씩 처리함 (VP_BATCH 무관; 공용 baseline 이라 고치지 않음).
#            caption: VideoPhy = OpenVid 전체 caption, VideoPhy-2 = 첫 문장 (없으면 앞 40 낱말; 공식 inference 의 generate max_length 256 이 prompt 를
#            포함해 긴 caption 이면 실패 → prompt ≤ 192 token 까지 자름, record/<mode>/captions_vp2.{csv,json}), VideoPhy-2 기록 = record/<mode>/videophy2_firstsent/.
# 출력:      workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_db_eval/<data key>/
#              record/clips/ft_352x640x81_fps16/<id>.mp4 (+ .json 지문), record/<mode>/{captions.csv, videophy/, db_aux_<arms>.{md,json}},
#              eval/<mode>/{videophy,videophy2}/, eval/<mode>/db_eval_<arms>.{md,json}
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
# 1. [Parser]
while (( $# )); do   # 인자: --num_gpus N 만 (나머지는 env; 모르는 인자는 거부)
  case "$1" in
    --num_gpus) [[ $# -ge 2 ]] || { echo "[db_eval] --num_gpus 다음에 값" >&2; exit 2; }; NUM_GPUS="$2"; shift 2 ;;
    --num_gpus=*) NUM_GPUS="${1#*=}"; shift ;;
    *) echo "[db_eval] 모르는 인자: $1 (--num_gpus N 만; 나머지는 env)" >&2; exit 2 ;;
  esac
done
[[ -n "${NUM_GPUS:-}" ]] && export NUM_GPUS   # DETACH 로 다시 띄울 때 인자 대신 env 로 전달
export CONFIG="${CONFIG:-a6000_12h}" OPENVID_ROOT="${OPENVID_ROOT:-datasets/openvid/motive_root}"
ARMS="${ARMS:-motive random}"; DB_STAGES="${DB_STAGES:-clips vp vp2 table}"; CLIP_MODE="${CLIP_MODE:-ft}"
CLIP_BATCH="${CLIP_BATCH:-8}"; VP_BATCH="${VP_BATCH:-4}"; N_BOOT="${N_BOOT:-10000}"; N_PERM="${N_PERM:-10000}"; NUM_GPUS="${NUM_GPUS:-1}"
VP2_RETRY="${VP2_RETRY:-2}"; export FLOW_MODE="${FLOW_MODE:-pair}"   # FLOW_MODE = motive_body.sh 와 같은 기본 (pair); H·W·T·fps = data key 의 res·fps (db_eval 이 읽음)
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0; unset SHARD_ID NUM_SHARDS
for v in CLIP_BATCH VP_BATCH N_BOOT N_PERM NUM_GPUS; do [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "[db_eval] ${v} 는 양의 정수" >&2; exit 2; }; done
[[ "${CLIP_MODE}" == ft || "${CLIP_MODE}" == orig ]] || { echo "[db_eval] CLIP_MODE 는 ft|orig" >&2; exit 2; }
for st in ${DB_STAGES}; do case "${st}" in clips|vp|vp2|table) ;; *) echo "[db_eval] 모르는 단계: ${st}" >&2; exit 2;; esac; done
FT_ARMS=""; for arm in ${ARMS}; do
  case "${arm}" in pool) ;; full_ft|random|motion_magnitude|vjepa_feat|wmreward|motive_wo_motion_mask|motive|voe_surprise) FT_ARMS+="${arm} ";;
    *) echo "[db_eval] 모르는 arm: ${arm}" >&2; exit 2;; esac; done
if [[ " ${DB_STAGES} " =~ \ (vp|vp2)\  ]]; then
  [[ "${GPU:-}" =~ ^[23](,[23])?$ && "${GPU}" != 2,2 && "${GPU}" != 3,3 ]] || { echo "[db_eval] GPU=2 또는 3 (또는 2,3; 이 서버는 GPU 2·3 만)" >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES="${GPU}"
  (( NUM_GPUS <= $(tr ',' '\n' <<< "${GPU}" | wc -l) )) || { echo "[db_eval] NUM_GPUS ${NUM_GPUS} > GPU (${GPU})" >&2; exit 2; }
fi
VP1="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics"; VP2="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto"
# arm 의 selected.csv·pool_valid 경로 = motive_body.sh 의 db 단계 명령 (DRY_RUN; 몸통과 같은 data key·arm key, 따로 계산하지 않음)
PLAN="$(env -u DRY_RUN -u DETACH DRY_RUN=1 MOTIVE_MODE=online ARMS="${FT_ARMS:-random}" STAGES=db bash "${ROOT}/shells/others/data_curation/motive_body.sh" 2>&1)" \
  || { echo "[db_eval] motive_body.sh (DRY_RUN STAGES=db) 실패:"; echo "${PLAN}" | tail -3; exit 2; } >&2
DBCMD="$(grep 'utils_local.motive.db_compare' <<< "${PLAN}" | head -1)"
[[ -n "${DBCMD}" ]] || { echo "[db_eval] motive_body.sh 에서 db 명령을 얻지 못함 (CONFIG=${CONFIG})" >&2; exit 2; }
ARMS_C="$(echo ${ARMS} | tr ' ' ',')"
DA=(--db_cmd "${DBCMD}" --arms "${ARMS_C}" --clip_mode "${CLIP_MODE}" --video_root "${OPENVID_ROOT}")
PATHS="$("${PY}" -m utils_local.motive.db_eval paths "${DA[@]}")" || { echo "[db_eval] 경로 계산 실패" >&2; exit 2; }
while IFS='=' read -r k v; do [[ "${k}" =~ ^[A-Z_0-9]+$ ]] && printf -v "P_${k}" '%s' "${v}"; done <<< "${PATHS}"   # P_OUT P_VIDEOS P_CAPTIONS P_EVAL_VP P_EVAL_VP2 P_RECORD_VP
LOG="${P_OUT}/record/log/db_eval_$(echo ${ARMS} | tr ' ' '+')_${CLIP_MODE}.log"
detach_if_requested "db_eval_$(echo ${ARMS} | tr ' ' '+')" "${LOG}"
echo "[db_eval] $(date '+%F %T') arms='${ARMS}' clip=${CLIP_MODE} stages='${DB_STAGES}' gpu=${CUDA_VISIBLE_DEVICES:-none} num_gpus=${NUM_GPUS} → ${P_OUT#"${ROOT}"/}"
# 2. [Run]
if [[ "${DRY_RUN}" != 1 && " ${DB_STAGES} " =~ \ (vp|vp2)\  ]]; then
  if [[ "${SHARE_GPU_LOCK:-0}" == 1 ]]; then echo "[db_eval] lock 공유 실행 (SHARE_GPU_LOCK=1)"
  else
    mkdir -p "${ROOT}/workdir/online/_locks"
    for g in ${GPU//,/ }; do exec {LFD}> "${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock"
      flock -n "${LFD}" || { echo "[db_eval] GPU ${g} lock 을 다른 실행이 쥠 (같이 돌리려면 SHARE_GPU_LOCK=1)" >&2; exit 2; }; done
  fi
fi
EA=(--videos "${P_VIDEOS}" --captions "${P_CAPTIONS}" --record_dir "${P_RECORD_VP}" --batch_size "${VP_BATCH}" --num_gpus "${NUM_GPUS}")
for st in ${DB_STAGES}; do
  case "${st}" in
    clips) run_cmd "${PY}" -m utils_local.motive.db_eval clips "${DA[@]}" --batch_size "${CLIP_BATCH}" --vp_batch "${VP_BATCH}" || exit $? ;;
    vp)    run_cmd "${PY}" -m utils_local.physbench.videophy_eval --bench videophy --ckpt "${VP1}" --eval_dir "${P_EVAL_VP}" "${EA[@]}" || exit $? ;;
    vp2)   # VideoPhy-2: 공식 generate max_length 256 (prompt 포함) → caption = 첫 문장 (captions_vp2.csv), 점수 기록도 따로 (videophy2_firstsent/)
      run_cmd "${PY}" -m utils_local.motive.db_eval vp2caps "${DA[@]}" --vp2_ckpt "${VP2}" || exit $?
      run_cmd "${PY}" -m utils_local.motive.vp2_retry --max_retry "${VP2_RETRY}" -- --bench videophy2 --ckpt "${VP2}" --eval_dir "${P_EVAL_VP2}" \
        --videos "${P_VIDEOS}" --captions "${P_CAPTIONS_VP2}" --record_dir "${P_RECORD_VP2}" --batch_size "${VP_BATCH}" --num_gpus "${NUM_GPUS}" || exit $? ;;
    table) run_cmd "${PY}" -m utils_local.motive.db_eval table "${DA[@]}" --n_boot "${N_BOOT}" --n_perm "${N_PERM}" --seed 0 --flow_mode "${FLOW_MODE}" \
             --vp1_ckpt "${VP1}" --vp2_ckpt "${VP2}" || exit $? ;;
  esac
done
echo "[Done] db_eval arms='${ARMS}' clip=${CLIP_MODE} $(date '+%F %T')"
