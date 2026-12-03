#!/bin/bash
# main_table_rest_wan21
# run_rest
# =====================================================================================================
# Exp: main_results / physical_aware — Wan2.1-T2V-1.3B 의 남은 method 만 학습 → VideoPhy → 자기 prompt 로 VideoPhy-2 · PhyGenBench → 표 (offline)
# 기본 method: vjs_infonce vjs_infonce_temporal vjs_rw_temporal (main_table_wan21.sh 를 ONLY 로 부름; 학습 clip VJS 측정이 먼저 돎)
# Run:     EVAL_SET=vpfirst10 bash shells/offline/exp_main/_all/main_table_rest_wan21.sh     (끊기면 같은 명령)
# 값:      EVAL_SET (vp344 기본 · vp10 · vpfirst<N>; VideoPhy-2·PhyGenBench prompt 수가 따라감)  ONLY (method 고르기)  GPUS="0 1"  Dry-run: DRY_RUN=1 …
# =====================================================================================================
export ONLY="${ONLY:-vjs_infonce vjs_infonce_temporal vjs_rw_temporal}"
exec bash "$(dirname "${BASH_SOURCE[0]}")/main_table_wan21.sh" "$@"
