#!/bin/bash
# =====================================================================================================
#  SMOKE=1: 이 4090 에서 아주 짧게 끝까지 돌려 보는 값 (학습 clip 4 · 1 step, 평가 prompt 1 개, 생성 2 step). 결과 폴더가 본 실험과 달라 섞이지 않음.
#  남의 GPU process 가 있으면 SMOKE 도 절대 돌리지 않는다 (사용자 지정 2026-11-18): gpu_yield 가 끝날 때까지 기다림.
#  값은 환경변수로 덮어씀. 지표는 점검용이라 표로 판단하지 않는다.
# =====================================================================================================
export B14_GATE="${B14_GATE:-none}"      # 1 step 학습이라 motion 항 감소 gate 를 볼 수 없음
export EVAL_SET="${EVAL_SET:-vp10first1}" CLIPS="${CLIPS:-4}" STEPS="${STEPS:-1}" NFE="${NFE:-2}"
case "${FRONT_METHOD:-}" in vjs_infonce|vjs_infonce_temporal) export BATCH="${BATCH:-2}";; esac   # step 당 clip 2 개 (negative 1 + positive 1)
