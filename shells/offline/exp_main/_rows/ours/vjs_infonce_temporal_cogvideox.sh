#!/bin/bash
# ours vjs_infonce_temporal (cogvideox) 행
# ours vjs_infonce_temporal (cogvideox)
# vjs_infonce_temporal (CogVideoX-5B, offline): temporal VJS split InfoNCE
# =====================================================================================================
# Exp: main_results / physical_aware / ours — 학습 → VideoREPA 공식 inference 생성 → VideoPhy
# Run:     bash shells/offline/exp_main/_rows/ours/vjs_infonce_temporal_cogvideox.sh    Dry-run: DRY_RUN=1 …    아주 짧게: SMOKE=1 …
# 몸통:    shells/others/physical_aware/cog_method.sh
# =====================================================================================================
FRONT_METHOD=vjs_infonce_temporal FRONT_MODE=offline
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_cogvideox.sh)" "$@"
