#!/bin/bash
# make_full_table_wan21
# make_table
# 본 비교 표 (Wan2.1-T2V-1.3B-Diffusers, online) — VideoPhy SA·PC, VideoPhy-2 SA·PC. 행 = workdir/Wan2.1-T2V-1.3B-Diffusers/<method>/… 의 같은 평가 설정 결과
# Run: bash shells/online/exp_main/_all/make_full_table_wan21.sh      Dry-run: DRY_RUN=1 …
unset H W T      # H·W·T 는 학습 크기 (표는 생성 크기: GEN_H·GEN_W·GEN_T)
TBL_CKPT=Wan2.1-T2V-1.3B-Diffusers TBL_SET=vp10 TBL_RES=256x448x81
[[ "${SMOKE:-0}" == 1 ]] && TBL_SET=vp10first1      # SMOKE=1 결과의 표
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_make_table.sh)"
