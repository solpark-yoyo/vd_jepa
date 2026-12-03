#!/bin/bash
# ===================================================================
#  CogVideoX-5b method 하나 = 한 shell 의 공통 앞단 (owner 2026-11-18). shells/{online,offline}/exp_main/_rows/{baselines,ours}/<method>_cogvideox.sh
#  가 FRONT_METHOD·FRONT_MODE 를 정하고 source. 여기서는 짧은 key=value 환경변수를 몸통 shell 의 값으로 옮기고 그 몸통을 exec 할 뿐 (논리는 몸통에만).
#    baseline · videorepa_released  → B15 (VideoREPA 공식 inference 생성 → VideoPhy·VideoPhy-2): online shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh,
#                                      offline shells/offline/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh   (B15_ARMS=<하나> B15_AUTHORS=0 B15_SKIP_TABLE=1)
#    base · videorepa · aprx_vjs · vjs_rw → B16 (학습 → 공식 inference 생성 → 평가): online shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh,
#                                      offline shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh   (B16_ARMS=<하나> B16_SKIP_TABLE=1 [offline: B16_BACKBONES=CogVideoX-5b B16_NO_AUTO_RELEASED=1])
#    vjs_rw_temporal · lpmc_trans · pgml · pgml_trans · vjs_infonce* → cog_method.sh. 없는 method: vjs_draft · wmreward → exit 2
#    VideoPhy-2·PhyGenBench 는 여기서 평가하지 않음: extra_benches_cogvideox.sh 가 자기 prompt 로 따로 생성해 평가
#  짧은 key (비우면 몸통 기본 = online 384×576×25·clip 8·40 step·vp10 seed 42 / offline 공식 480×720×49·VideoPhy 344 seed 42·B16 offline 학습 값):
#    평가  EVAL_SET (vp10 | vp344 | vpfirst<N>; 그 밖은 PROMPTS=<파일> 도) · EVAL_SEED (B15 method 는 42 만) · H W T (생성·학습 해상도) · PROMPTS
#    학습  LR STEPS CLIPS BATCH SEED · RANK ALPHA WARMUP (online 만; offline 은 공식 r 128·α 64 고정, WARMUP 은 됨)
#    method videorepa: LAYER DS COEF MARGIN · aprx_vjs: LAM LAM_MODE TOPK JT JS (JT·JS 는 online 만) · vjs_rw: BETA SIGN GROUP JT
#  판정·log: workdir/CogVideoX-5b/_runs/physical_aware/<method>_cogvideox/  (LoRA 자리 ID 는 B16 그대로 → 이미 학습한 LoRA 를 그대로 씀)
#  결과: workdir/CogVideoX-5b/<method>/<k=v>/…/seed=S/{results,eval/physical_aware/{videophy,videophy2},record}/<setting>/ (shells/others/_paths.sh 규칙)
# ===================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
_FR_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
[[ -n "${ROOT:-}" ]] || ROOT="${_FR_ROOT}"
source "${ROOT}/shells/others/_paths.sh"
FM="${FRONT_METHOD:?FRONT_METHOD 가 없음}"; FMODE="${FRONT_MODE:?FRONT_MODE (online|offline) 가 없음}"
_fr_die() { echo "[front ${FM}_cogvideox ${FMODE}] $1" >&2; exit "${2:-2}"; }
[[ "${FMODE}" == online || "${FMODE}" == offline ]] || _fr_die "FRONT_MODE 는 online|offline: ${FMODE}"
_fr_set() {   # _fr_set <짧은 이름> <몸통 변수>: 짧은 이름이 정해져 있으면 몸통 변수로 export
  [[ -n "${!1+x}" ]] || return 0
  [[ -n "${!1}" ]] || _fr_die "$1 가 빈 값"
  export "$2=${!1}"
}
_fr_no() { local k; for k in "$@"; do [[ -z "${!k+x}" ]] || _fr_die "${k} 는 ${FM} (${FMODE}) 에서 바꿀 수 없음 (몸통이 고정)"; done; }
_fr_prompts() {   # EVAL_SET → prompt 파일 (vp10 = prompts_vp10.txt; vp344·vpfirst<N> = 몸통 기본 (VideoPhy 전체); 그 밖은 PROMPTS 필요)
  if [[ -n "${PROMPTS:-}" ]]; then echo "${PROMPTS}"; return 0; fi
  case "$1" in vp10) echo "${ROOT}/examples/assets/physical_aware/prompts_vp10.txt";; vp344|vpfirst[0-9]*) echo "";; *) _fr_die "EVAL_SET=$1 은 PROMPTS=<파일> 과 같이";; esac
}
_fr_check_set() {   # _fr_check_set <EVAL_SET> <prompt 파일>: 폴더 이름의 prompt 수를 그 파일이 채우는지 (vp10 = 10 줄, vp344 = 344 줄, vpfirst<N> = N ≥ 1 줄 이상)
  local n; [[ "$1" == vp10 || "$1" == vp344 || "$1" == vpfirst* ]] || return 0
  [[ "$1" == vp10 || "$1" == vp344 || "$1" =~ ^vpfirst[1-9][0-9]*$ ]] || _fr_die "EVAL_SET=$1: vpfirst<N> 의 N 은 1 이상의 정수"
  [[ -f "$2" ]] || _fr_die "EVAL_SET=$1 의 prompt 파일 없음: $2" 3
  n="$(grep -c . "$2")"
  if [[ "$1" == vp10 ]]; then [[ "${n}" == 10 ]] || _fr_die "EVAL_SET=vp10 인데 $2 는 ${n} 줄"
  elif [[ "$1" == vp344 ]]; then [[ "${n}" == 344 ]] || _fr_die "EVAL_SET=vp344 인데 $2 는 ${n} 줄"
  else (( n >= ${1#vpfirst} )) || _fr_die "EVAL_SET=$1 인데 $2 는 ${n} 줄"; fi
}
_fr_limit() {   # EVAL_SET → 생성·평가에 쓸 prompt 수 (vp10·vp344 = 파일 전체 0, vpfirst<N> = N, 그 밖 = 빈 값: 몸통 기본)
  case "$1" in vp10|vp344) echo 0;; vpfirst*) echo "${1#vpfirst}";; esac
}
VP_FULL="${ROOT}/utils_local/third_party/VideoREPA/inference/videophy.txt"   # VideoPhy 공식 344 prompt (B15 inference)
VP_EVAL="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt"   # 같은 344 prompt 의 평가 쪽 파일 (B16 몸통 기본)
RUN_ID="${FM}_cogvideox"
export B15_VP2=0 B16_VP2=0
if [[ "${SMOKE:-0}" == 1 ]]; then   # 아주 짧게: clip 4 · 3 step (공식 optimizer 의 최소) · prompt 1 개 · 생성 2 step
  export EVAL_SET="${EVAL_SET:-vp10first1}" PROMPTS="${PROMPTS:-${ROOT}/examples/assets/physical_aware/prompts_smoke1.txt}" B15_STEPS="${B15_STEPS:-2}" B16_GEN_STEPS="${B16_GEN_STEPS:-2}" B16_COG_STEPS="${B16_COG_STEPS:-2}" NFE="${NFE:-2}"
  case "${FM}" in baseline|videorepa_released) ;; *) export CLIPS="${CLIPS:-4}" STEPS="${STEPS:-3}"; case "${FM}" in vjs_infonce*) export BATCH="${BATCH:-2}";; esac;; esac
fi
ES="${EVAL_SET:-$([[ "${FMODE}" == online ]] && echo vp10 || echo vp344)}"; _wd_name prompts "${ES}" || exit 2
case "${FM}" in
  baseline|videorepa_released)
    _fr_no LR STEPS CLIPS BATCH SEED RANK ALPHA WARMUP LAYER DS COEF MARGIN LAM LAM_MODE TOPK JT JS BETA SIGN GROUP
    [[ "${EVAL_SEED:-42}" == 42 ]] || _fr_die "B15 (VideoREPA 공식 inference) 는 seed 42 만 (EVAL_SEED=${EVAL_SEED})"
    export B15_ARMS="${FM}" B15_AUTHORS=0 B15_SKIP_TABLE=1 B15_RUN_ID="${RUN_ID}"
    _fr_set H B15_H; _fr_set W B15_W; _fr_set T B15_T
    if [[ "${FMODE}" == online ]]; then h="${B15_H-384}"; w="${B15_W-576}"; t="${B15_T-25}"; else h="${B15_H:-480}"; w="${B15_W:-720}"; t="${B15_T:-49}"; fi
    export B15_SETTING="${B15_SETTING:-$(wd_setting "${ES}" 42 1 "${h:-480}x${w:-720}x${t:-49}")}" || exit 2
    p="$(_fr_prompts "${ES}")" || exit 2; [[ -n "${p}" ]] || p="${VP_FULL}"   # vp344·vpfirst<N>: online 기본 (prompts_vp10) 이 아니라 전체 파일을 명시
    _fr_check_set "${ES}" "${p}"; export B15_PROMPTS="${p}"
    lim="$(_fr_limit "${ES}")"; [[ -z "${lim}" ]] || export B15_LIMIT="${lim}"
    BODY="${ROOT}/shells/${FMODE}/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh";;
  base|videorepa|aprx_vjs|vjs_rw)
    case "${FM}" in aprx_vjs) ARM=aprx_vjs_loss;; *) ARM="${FM}";; esac
    export B16_ARMS="${ARM}" B16_SKIP_TABLE=1 B16_RUN_ID="${RUN_ID}"
    _fr_set LR B16_LR; _fr_set STEPS B16_STEPS; _fr_set CLIPS B16_CLIPS; _fr_set BATCH B16_BATCH; _fr_set SEED B16_SEED; _fr_set EVAL_SEED B16_EVAL_SEED
    _fr_set LAYER B16_REPA_LAYER; _fr_set DS B16_REPA_DS; _fr_set COEF B16_REPA_COEF; _fr_set MARGIN B16_REPA_MARGIN
    _fr_set LAM B16_VJS_LAMBDA0; _fr_set LAM_MODE B16_VJS_LAMBDA_MODE; _fr_set TOPK B16_VJS_K
    _fr_set BETA B16_RW_BETA; _fr_set SIGN B16_RW_SIGN; _fr_set GROUP B16_RW_GROUP
    [[ "${FM}" == vjs_rw ]] && _fr_set JT B16_RW_JT
    p="$(_fr_prompts "${ES}")" || exit 2; [[ -n "${p}" ]] || p="${B16_EVAL_PROMPTS:-${VP_EVAL}}"   # vp344·vpfirst<N>: 전체 파일을 명시
    _fr_check_set "${ES}" "${p}"; export B16_EVAL_PROMPTS="${p}"
    lim="$(_fr_limit "${ES}")"; [[ -z "${lim}" ]] || export B16_EVAL_LIMIT="${lim}"   # 생성·평가 확인 둘 다 이 값 (이미 있던 B16_EVAL_LIMIT 은 덮어씀)
    if [[ "${FMODE}" == online ]]; then
      _fr_set RANK B16_RANK; _fr_set ALPHA B16_ALPHA; _fr_set WARMUP B16_WARMUP; _fr_set H B16_H; _fr_set W B16_W; _fr_set T B16_T
      [[ "${FM}" == aprx_vjs ]] && { _fr_set JT B16_VJS_JT; _fr_set JS B16_VJS_JSTRIDE; }
      [[ "${FM}" == vjs_rw ]] && _fr_no JS
      export B16_SETTING="${B16_SETTING:-$(wd_setting "${ES}" "${B16_EVAL_SEED:-42}" 1 "${B16_H:-384}x${B16_W:-576}x${B16_T:-25}")}" || exit 2
      BODY="${ROOT}/shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh"
    else
      _fr_no RANK ALPHA JS; [[ "${FM}" == aprx_vjs ]] && _fr_no JT
      _fr_set WARMUP B16_COG_WARMUP; _fr_set H B16_COG_H; _fr_set W B16_COG_W; _fr_set T B16_COG_T
      export B16_BACKBONES=CogVideoX-5b B16_NO_AUTO_RELEASED=1 B16_PROMPTSET="${ES}"
      BODY="${ROOT}/shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh"
    fi;;
  vjs_rw_temporal|lpmc_trans|pgml|pgml_trans|vjs_infonce|vjs_infonce_temporal)
    source "$(wd_shell common/physical_aware/cog_method.sh)" "$@"; exit $?;;
  vjs_draft|wmreward)
    _fr_die "${FM} 는 CogVideoX-5b 몸통이 없음 — Wan 판 ${FM}_wan.sh";;
  *) _fr_die "모르는 method: ${FM}";;
esac
[[ -f "${BODY}" ]] || _fr_die "몸통 shell 없음: ${BODY}" 3
echo "[front ${RUN_ID} ${FMODE}] → $(basename "${BODY}") ($(env | grep -E '^B1[56]_' | sort | tr '\n' ' '))"
exec bash "${BODY}" "$@"
