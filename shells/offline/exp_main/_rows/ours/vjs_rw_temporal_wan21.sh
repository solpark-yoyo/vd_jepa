#!/bin/bash
# ours vjs_rw_temporal (wan21) 행
# ours vjs_rw_temporal (wan21)
# vjs_rw_temporal (Wan2.1-T2V-1.3B, offline): VJS − shuffle VJS 가중 flow matching LoRA
# =====================================================================================================
# Exp: main_results / physical_aware / ours — method 하나를 학습 → 생성 → VideoPhy·VideoPhy-2 평가까지
# Run:     bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan21.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan21.sh      Detach: DETACH=1 …
# 값·기본: shells/others/physical_aware/_wan21_env.sh, _front_wan.sh 머리말   표: make_full_table_wan21.sh
# 결과:    workdir/Wan2.1-T2V-1.3B-Diffusers/vjs_rw_temporal/…
# =====================================================================================================
FRONT_METHOD=vjs_rw_temporal; FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/_wan21_env.sh)"
source "$(wd_shell common/physical_aware/_front_wan.sh)" "$@"
