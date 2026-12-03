#!/bin/bash
# =====================================================================================================
#  Wan2.1-T2V-1.3B front-end 공통 값 (run_<method>_wan21.sh 가 _front_wan.sh 앞에서 source). 몸통 (B9·B14·B18) 은 Wan2.2 와 같은 것을 씀.
#  바탕: ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers (shells/others/check/convert_wan21_diffusers.sh 로 만듦)
#  생성: online = 256×448×81, 20 step (이 4090 에서 작게) · offline = 공식 480×832×81, 50 step. 모두 CFG 6, 16 fps. frame 81 은 PhysVid 구조 (7 구간 × latent 3) 에 맞춘 값.
#  학습 크기: online 256×448×17, offline 480×832×81. SMOKE=1 = 아주 작게 (_smoke_env.sh). 값은 짧은 이름 환경변수로 덮어씀 (_front_wan.sh 머리말).
# =====================================================================================================
export WAN_BACKBONE=wan21 WAN_DATA_PREFIX=wan21 B9_PAPER_EVAL_ONLY=1     # 평가는 논문 지표 (VideoPhy·VideoPhy-2) 만
export DS="${DS:-2}"                                                     # VideoREPA teacher 입력을 5B 와 같은 크기로 (1.3B 는 token 이 2 배 촘촘)
export WAN_CKPT="${WAN_CKPT:-${ROOT:?}/ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers}"
[[ "${SMOKE:-0}" == 1 ]] && source "$(wd_shell common/physical_aware/_smoke_env.sh)"
if [[ "${FRONT_MODE:?}" == offline ]]; then
  export B9_JSTRIDE="${B9_JSTRIDE:-5}" B9_VJS_JSTRIDE="${B9_VJS_JSTRIDE:-5}" B18_RW_JS="${B18_RW_JS:-5}"   # VJS 창 16 장 × 5 = 80 frame (학습 81 frame 안)
  export H="${H:-480}" W="${W:-832}" T="${T:-81}" GEN_H="${GEN_H:-480}" GEN_W="${GEN_W:-832}" GEN_T="${GEN_T:-81}" NFE="${NFE:-50}"
else
  export GEN_H="${GEN_H:-256}" GEN_W="${GEN_W:-448}" GEN_T="${GEN_T:-81}" NFE="${NFE:-20}"
fi
