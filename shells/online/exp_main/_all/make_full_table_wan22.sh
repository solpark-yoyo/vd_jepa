#!/bin/bash
# make_full_table_wan22
# make_table
# 본 비교 표 (Wan2.2-TI2V-5B-Diffusers, online) — VideoREPA 4 열 (VideoPhy SA·PC, VideoPhy-2 SA·PC) + 범주별, 0–1, 표시 이름 baseline · base · VideoREPA · … · ours (…)
# =====================================================================================================
# 행 = workdir/Wan2.2-TI2V-5B-Diffusers/<method>/… 중 같은 평가 설정의 videophy 결과가 있는 method 폴더 전부 (method 마다 run_<method>_wan.sh 로 만든 것).
#   같은 method 의 설정 폴더가 여럿이면 다른 key 를 이름 뒤에 (예 "ours (vjs_infonce) neg=0.25"). 평가 조건 (생성 설정·video·caption·평가기) 이 다르면 멈춤.
# 값 (환경변수): 기본 setting = vp10_seed42_256x448x17; SETTING=… 또는 EVAL_SET EVAL_SEED H W T, ROWS=base,videorepa,… (고르기), DRY_RUN=1 (행만 출력)
# Run:     bash shells/online/exp_main/_all/make_full_table_wan22.sh        Dry-run: DRY_RUN=1 bash shells/online/exp_main/_all/make_full_table_wan22.sh
# 결과:    workdir/Wan2.2-TI2V-5B-Diffusers/_tables/physical_aware/videophy/<setting>/main/main_table.{csv,md,json}, main_table_rows.tsv (CPU 만)
# =====================================================================================================
TBL_CKPT=Wan2.2-TI2V-5B-Diffusers TBL_SET=vp10 TBL_RES=256x448x17
[[ "${SMOKE:-0}" == 1 ]] && TBL_SET=vp10first1      # SMOKE=1 결과의 표
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_make_table.sh)"
