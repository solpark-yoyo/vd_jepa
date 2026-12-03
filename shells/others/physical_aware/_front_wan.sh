#!/bin/bash
# ===================================================================
#  method 하나 (Wan2.2-TI2V-5B) 를 학습 → 생성 → 평가까지 도는 front-end 의 공통 몸 (2026-11-18 owner 지시, workdir 규칙 shells/others/_paths.sh).
#  shells/{online,offline}/exp_main/_rows/{baselines,ours}/<method>_wan.sh 가 FRONT_METHOD·FRONT_MODE 를 정하고 source.
#  여기는 짧은 이름 (key=value 환경변수) → 기존 몸통 변수로 옮기기만 하고, 실제 일은 기존 몸통이 arm 하나로 함:
#    lora_loss_arms_body.sh   baseline · base · videorepa · aprx_vjs · vjs_rw · vjs_rw_temporal · vjs_draft   (B9_ARMS=<code 이름>, B9_SKIP_TABLE=1)
#    motion_loss_lora_body.sh  pgml · pgml_trans · lpmc_trans                                                (B14_ARMS=<code 이름>, B14_SKIP_TABLE=1)
#    wmreward_bon_body.sh  wmreward (학습 없음, 같은 setting 의 baseline 생성이 먼저 있어야 함)                (B13_TABLE=0)
#    run_B18 vjs_infonce · vjs_infonce_temporal (vjs_infonce_lora_improves_phys.sh 가 wd_method_dir 을 쓰면 그것, 아니면 vjs_infonce_lora_improves_phys.sh.new_layout; B18_SKIP_TABLE=1)
#  표 (여러 method 를 한 표로) 는 shells/{online,offline}/exp_main/_all/make_full_table_<model>.sh.
#  결과: workdir/Wan2.2-TI2V-5B-Diffusers/<method>/<k=v>/…/seed=S/{results/<setting>, eval/physical_aware/{videophy,videophy2}/<setting>, eval/train,
#        record/{<setting>,train}}, 실행 단위 (판정 json·log·stage 시간) workdir/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/<method>/
#
#  짧은 이름 (비우면 기본값; 값은 넘긴 그대로 폴더 이름이 됨):
#    공통   H W T (학습 해상도) CLIPS STEPS LR RANK BATCH SEED STOP_AFTER
#    평가   EVAL_SET (vp10 · vp344 · vpfirst<N>) EVAL_SEED EVAL_SEEDS (seed 수) GEN_H GEN_W GEN_T (기본 = 학습 해상도) NFE
#    method LAM LAM_MODE TOPK JT JS (aprx_vjs·vjs_draft: 근사 VJS 창; vjs_rw*: 학습 clip VJS 창) BETA SIGN GROUP (vjs_rw*)
#           TEACHER LAYER DS COEF MARGIN (videorepa) NEG TAU K NNEG (vjs_infonce*; BATCH = step 당 clip 수) NCAND (wmreward)
#  기본: online = 학습 clip 8 · 40 step · rank 16 · lr 1e-4 · seed 0 · Wan 256×448×17 NFE 20 · 평가 vp10 seed 42 (B2c·B14·B18 online 과 같은 값),
#        method hp = ckpt/lora_ckpt 의 online hp 폴더 값 (aprx_vjs λ 0.1 k 3 jT 8 s 2, videorepa VideoMAEv2 L13 ds1 c0.5 m0.1, vjs_rw β1 s1 g all,
#        pgml* λ sched 0.1, vjs_infonce λ gradnorm 0.1 q 0.1 B 4 n 1 K 1 τ 0.1, wmreward 후보 4).
#        offline = shells/offline/physical_aware/_cfg.sh (VideoPhy 344 seed 42, Wan 480×832×97 NFE 50, 학습 clip 전체 · 200 step).
# ===================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
[[ -n "${FRONT_METHOD:-}" && -n "${FRONT_MODE:-}" ]] || { echo "[front] FRONT_METHOD·FRONT_MODE 를 정한 run_<method>_wan.sh 에서 source" >&2; exit 2; }
[[ "${FRONT_MODE}" == online || "${FRONT_MODE}" == offline ]] || { echo "[front] FRONT_MODE 는 online|offline: ${FRONT_MODE}" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_paths.sh"
[[ "${SMOKE:-0}" == 1 ]] && source "$(dirname "${BASH_SOURCE[0]}")/_smoke_env.sh"   # SMOKE=1: 아주 짧게
[[ "${FRONT_MODE}" == offline && "${WAN_BACKBONE:-wan}" == wan ]] && source "$(dirname "${BASH_SOURCE[0]}")/_wan22_official_env.sh"   # offline Wan2.2 = 공식 model card 설정
FRONT_CFG_DIR="${ROOT}/shells/${FRONT_MODE}/physical_aware"
export B9_VP2=0 B14_VP2=0 B18_VP2=0   # 여기서는 VideoPhy 만. VideoPhy-2·PhyGenBench 는 자기 prompt 로 따로 생성해 평가 (run_bench_<model>.sh)
VP_TXT="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt"
VP10_TXT="${ROOT}/examples/assets/physical_aware/prompts_vp10.txt"
SMOKE_TXT="${ROOT}/examples/assets/physical_aware/prompts_smoke1.txt"
# 짧은 이름은 _cfg.sh 가 같은 이름 (T·LR·STEPS·BATCH·GEN_T …, B1·B3 용) 을 export 하므로 처음에 U_<이름> 으로 떠 둠 → 이 뒤로는 U_* 만 읽음
FRONT_KEYS=(H W T CLIPS STEPS LR RANK BATCH SEED STOP_AFTER EVAL_SET EVAL_SEED EVAL_SEEDS GEN_H GEN_W GEN_T NFE LAM LAM_MODE TOPK JT JS
  BETA SIGN GROUP TEACHER LAYER DS COEF MARGIN NEG TAU K NNEG NCAND)
# DETACH=1 은 같은 script 를 다시 실행하는데, 그때 환경에는 _cfg.sh 가 export 한 T·STEPS·BATCH … 가 남아 있음 → 처음 받은 값 (U_*) 을 export 해 두고 다시 읽지 않음 (Codex r1)
if [[ "${FRONT_U_SAVED:-0}" != 1 ]]; then
  for _k in "${FRONT_KEYS[@]}"; do printf -v "U_${_k}" '%s' "${!_k-}"; export "U_${_k}"; done
  export FRONT_U_SAVED=1
fi
fx() { local s="U_$1" t; shift; [[ -n "${!s:-}" ]] || return 0; for t in "$@"; do export "${t}=${!s}"; done; }   # fx <짧은 이름> <몸통 변수…>
front_eval_set() {   # EVAL_SET → FE_PROMPTS FE_LIMIT FE_PSET
  FE_PSET="${U_EVAL_SET:-$([[ "${FRONT_MODE}" == online ]] && echo vp10 || echo vp344)}"
  case "${FE_PSET}" in
    vp10) FE_PROMPTS="${VP10_TXT}"; FE_LIMIT=0;;
    vp10first1) FE_PROMPTS="${SMOKE_TXT}"; FE_LIMIT=0;;
    vp344) FE_PROMPTS="${VP_TXT}"; FE_LIMIT=0;;
    vpfirst[0-9]*) FE_PROMPTS="${VP_TXT}"; FE_LIMIT="${FE_PSET#vpfirst}";;
    *) echo "[front] EVAL_SET 은 vp10 · vp10first1 · vp344 · vpfirst<N>: ${FE_PSET}" >&2; exit 2;;
  esac
}
front_eval_set
FE_SEED="${U_EVAL_SEED:-42}"; FE_SEEDS="${U_EVAL_SEEDS:-1}"
case "${FRONT_METHOD}" in
  baseline|base|videorepa|aprx_vjs|vjs_rw|vjs_rw_temporal|vjs_draft)
    case "${FRONT_METHOD}" in aprx_vjs) ARM=aprx_vjs_loss;; vjs_rw_temporal) ARM=vjs_rw_contrastive;; *) ARM="${FRONT_METHOD}";; esac
    export B9_ARMS="${ARM}" B9_SKIP_TABLE=1 TODO_RUN_ID="${FRONT_METHOD}"
    fx H B9_H; fx W B9_W; fx T B9_T; fx CLIPS B9_CLIPS; fx STEPS B9_STEPS; fx LR B9_LR; fx RANK B9_RANK; fx BATCH B9_BATCH; fx SEED B9_SEED
    fx STOP_AFTER B9_STOP_AFTER; fx NFE B9_NFE; fx LAM B9_VJS_LAMBDA0; fx LAM_MODE B9_VJS_LAMBDA_MODE; fx TOPK B9_VJS_K
    case "${ARM}" in aprx_vjs_loss|vjs_draft) fx JT B9_VJS_JT; fx JS B9_VJS_JSTRIDE;; vjs_rw|vjs_rw_contrastive) fx JT B9_JT; fx JS B9_JSTRIDE;; esac
    fx BETA B9_RW_BETA; fx SIGN B9_RW_SIGN; fx GROUP B9_RW_GROUP
    fx TEACHER B9_REPA_TEACHER; fx LAYER B9_REPA_LAYER; fx DS B9_REPA_DS; fx COEF B9_REPA_COEF; fx MARGIN B9_REPA_MARGIN
    if [[ "${FRONT_MODE}" == online ]]; then export B9_CLIPS="${B9_CLIPS:-8}" B9_STEPS="${B9_STEPS:-40}"; fi   # online _cfg 기본 (clip 2·3 step 시험) 대신 B2c 값
    export B9_EVAL_PROMPTS="${FE_PROMPTS}" B9_EVAL_LIMIT="${FE_LIMIT}" B9_EVAL_SEED0="${FE_SEED}" B9_EVAL_SEEDS="${FE_SEEDS}" B9_PROMPT_SET="${FE_PSET}"
    source "${FRONT_CFG_DIR}/_cfg.sh"
    export B9_GEN_H="${U_GEN_H:-${U_H:-${B9_GEN_H}}}" B9_GEN_W="${U_GEN_W:-${U_W:-${B9_GEN_W}}}" B9_GEN_T="${U_GEN_T:-${U_T:-${B9_GEN_T}}}"
    TODO_ID=B9; TODO_NAME="${FRONT_METHOD} (Wan, ${FRONT_MODE})"; TODO_TITLE="${FRONT_METHOD} 한 arm: 학습 → 생성 → VideoPhy·VideoPhy-2·정확 VJS·지표"
    TODO_CRITERION="표 없음 (arm 하나; 비교는 make_full_table_wan22.sh)"
    source "$(wd_shell common/physical_aware/lora_loss_arms_body.sh)" || exit 2;;
  pgml|pgml_trans|lpmc_trans)
    case "${FRONT_METHOD}" in pgml) ARM=pgml_loss;; pgml_trans) ARM=pgml_trans_loss;; lpmc_trans) ARM=ours_trans_loss;; esac
    case "${FE_PSET}" in vp10|vp10first1|vp344) ;; *) echo "[front] ${FRONT_METHOD} (B14 몸통) 은 EVAL_SET vp10·vp10first1·vp344 만 (prompt 앞 N 개 고르기 없음)" >&2; exit 2;; esac
    export B14_ARMS="${ARM}" B14_SKIP_TABLE=1 TODO_RUN_ID="${FRONT_METHOD}" B14_EXT_ARMS="" B14_PROMPTS="${FE_PROMPTS}" B14_PROMPT_SET="${FE_PSET}"
    export B14_EVAL_SEED0="${FE_SEED}" B14_EVAL_SEEDS="${FE_SEEDS}"
    fx H B14_H; fx W B14_W; fx T B14_T; fx CLIPS B14_CLIPS; fx STEPS B14_STEPS; fx LR B14_LR; fx RANK B14_RANK; fx BATCH B14_BATCH; fx SEED B14_SEED
    fx STOP_AFTER B14_STOP_AFTER; fx NFE B14_NFE; fx LAM B14_LAMBDA0; fx LAM_MODE B14_LAMBDA_MODE
    source "${FRONT_CFG_DIR}/_cfg.sh"
    export B14_GEN_H="${U_GEN_H:-${U_H:-${B14_GEN_H}}}" B14_GEN_W="${U_GEN_W:-${U_W:-${B14_GEN_W}}}" B14_GEN_T="${U_GEN_T:-${U_T:-${B14_GEN_T}}}"
    # B14_REF_CONF: 같은 학습 data 의 base arm conf (있을 때만; 학습 입력 ident.data 비교)
    _bc="$(wd_method_dir "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" base res="${B14_H}x${B14_W}x${B14_T}" clips="${B14_CLIPS/#0/all}" steps="${B14_STEPS}" \
      lr="${B14_LR}" rank="${B14_RANK}" batch="${B14_BATCH}" seed="${B14_SEED}")/record/train/conf.json" || exit 2
    export B14_REF_CONF="${B14_REF_CONF-$([[ -f "${_bc}" ]] && echo "${_bc}")}"
    TODO_ID=B14; TODO_NAME="${FRONT_METHOD} (Wan, ${FRONT_MODE})"; TODO_TITLE="${FRONT_METHOD} 한 arm: 학습 → 생성 → VideoPhy·VideoPhy-2"
    TODO_CRITERION="표 없음 (arm 하나; 비교는 make_full_table_wan22.sh); 생성 전 motion 항 감소 gate (${B14_GATE:-d})"
    source "$(wd_shell common/physical_aware/motion_loss_lora_body.sh)" || exit 2;;
  wmreward)
    export TODO_RUN_ID=wmreward B13_TABLE=0 B13_WAIT_FOR="" B13_EVAL_PROMPTS="${FE_PROMPTS}"
    export B9_EVAL_PROMPTS="${FE_PROMPTS}" B9_EVAL_LIMIT="${FE_LIMIT}" B9_EVAL_SEED0="${FE_SEED}" B9_EVAL_SEEDS="${FE_SEEDS}" B9_PROMPT_SET="${FE_PSET}"
    fx NCAND B13_N_CAND; fx NFE B9_NFE
    source "${FRONT_CFG_DIR}/_cfg.sh"
    export B9_GEN_H="${U_GEN_H:-${U_H:-${B9_GEN_H}}}" B9_GEN_W="${U_GEN_W:-${U_W:-${B9_GEN_W}}}" B9_GEN_T="${U_GEN_T:-${U_T:-${B9_GEN_T}}}"
    TODO_ID=B13; TODO_NAME="wmreward (Wan, ${FRONT_MODE})"; TODO_TITLE="WMReward V-JEPA 2 surprise Best-of-N (학습 없음)"
    TODO_CRITERION="표 없음 (비교는 make_full_table_wan22.sh); slot 모두 후보 surprise 유한, VideoPhy·VideoPhy-2 완료"
    source "$(wd_shell common/physical_aware/wmreward_bon_body.sh)" || exit 2;;
  vjs_infonce|vjs_infonce_temporal)
    case "${FE_PSET}" in vp10|vp10first1|vp344|vpfirst[1-9]*) ;; *) echo "[front] ${FRONT_METHOD} (B18) 은 EVAL_SET vp10·vp10first1·vp344·vpfirst<N> 만" >&2; exit 2;; esac
    export B18_ARMS="${FRONT_METHOD}" B18_SKIP_TABLE=1 B18_RUN_ID="${FRONT_METHOD}" B18_MODE="${FRONT_MODE}" B18_PROMPT_SET="${FE_PSET}" B18_EVAL_SEED="${FE_SEED}"
    [[ "${FE_SEEDS}" == 1 ]] || { echo "[front] ${FRONT_METHOD} (B18) 은 EVAL_SEEDS 1 만" >&2; exit 2; }
    [[ "${FE_PSET}" == vp10 ]] && export B18_EVAL_PROMPTS="${B18_EVAL_PROMPTS:-${VP10_TXT}}"
    [[ "${FE_PSET}" == vp344 ]] && export B18_EVAL_PROMPTS="${B18_EVAL_PROMPTS:-${VP_TXT}}"
    [[ "${FE_PSET}" == vpfirst* ]] && export B18_EVAL_PROMPTS="${B18_EVAL_PROMPTS:-${VP_TXT}}" B18_EVAL_LIMIT="${FE_LIMIT}"
    [[ "${FE_PSET}" == vp10first1 ]] && export B18_EVAL_PROMPTS="${B18_EVAL_PROMPTS:-${SMOKE_TXT}}"
    if [[ "${FRONT_MODE}" == offline ]]; then   # offline 값 = _cfg.sh 의 B9 학습·생성 값 (H100: gpu_yield·4090 lock 없음)
      source "${FRONT_CFG_DIR}/_cfg.sh"
      export B18_H="${B18_H:-${B9_H}}" B18_W="${B18_W:-${B9_W}}" B18_T="${B18_T:-${B9_T}}" B18_STEPS="${B18_STEPS:-${B9_STEPS}}" B18_NFE="${B18_NFE:-${B9_NFE}}"
      export B18_CLIPS="${B18_CLIPS:-${U_CLIPS:-${B9_CLIPS/#0/all}}}" B18_OFFLOAD="${B18_OFFLOAD:-1}" B18_GPU_WAIT="${B18_GPU_WAIT:-0}" GPU_LOCK="${GPU_LOCK-}"
      export B18_RW_JT="${B18_RW_JT:-${B9_JT}}" B18_RW_JS="${B18_RW_JS:-${B9_JSTRIDE}}"   # rw 측정 창 = offline B9 가 만드는 값 (캐시 이름·split 확인이 같은 창을 봄)
    fi
    fx H B18_H; fx W B18_W; fx T B18_T; fx CLIPS B18_CLIPS; fx STEPS B18_STEPS; fx LR B18_LR; fx RANK B18_RANK; fx SEED B18_SEED; fx NFE B18_NFE
    fx STOP_AFTER B18_STOP_AFTER; fx LAM B18_LAMBDA0; fx LAM_MODE B18_LAMBDA_MODE; fx NEG B18_NEG_Q; fx TAU B18_TAU; fx K B18_N_POS; fx NNEG B18_N_NEG_BATCH
    fx BATCH B18_BATCH_CLIPS
    if [[ "${WAN_BACKBONE:-wan}" != wan ]]; then export B18_WAN="${WAN_CKPT:?}"; fx GEN_H B18_GEN_H; fx GEN_W B18_GEN_W; fx GEN_T B18_GEN_T; fi
    # B18 은 학습 해상도로 생성함: 다른 생성 크기는 받지 않음 (폴더 이름과 실제 평가 조건이 어긋나지 않게; Codex r1)
    for _p in "GEN_H:${B18_H:-256}" "GEN_W:${B18_W:-448}" "GEN_T:${B18_T:-17}"; do
      _s="U_${_p%%:*}"
      [[ "${WAN_BACKBONE:-wan}" != wan || -z "${!_s:-}" || "${!_s}" == "${_p#*:}" ]] || { echo "[front] ${FRONT_METHOD} (B18) 은 학습 해상도로 생성: ${_p%%:*}=${!_s} 는 ${_p#*:} 와 달라 받지 않음" >&2; exit 2; }
    done
    B18_SH="${ROOT}/shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh"
    grep -q wd_method_dir "${B18_SH}" 2> /dev/null || B18_SH="${B18_SH}.new_layout"   # 돌고 있는 vjs_infonce_lora_improves_phys.sh 는 고치지 않음 (새 판이 덮어쓰기 전엔 .new_layout)
    [[ -f "${B18_SH}" ]] || { echo "[front] B18 shell 없음: ${B18_SH}" >&2; exit 2; }
    exec bash "${B18_SH}" "$@";;
  *) echo "[front] 모르는 FRONT_METHOD: ${FRONT_METHOD}" >&2; exit 2;;
esac
