#!/bin/bash
# baseline pgml_trans (cogvideox) 행
# baseline pgml_trans (cogvideox)
# pgml_trans (CogVideoX-5B, offline): L_FM + λ·PGML translation
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — 학습 → VideoREPA 공식 inference 생성 → VideoPhy
# Run:     bash shells/offline/exp_main/_rows/baselines/pgml_trans_cogvideox.sh    Dry-run: DRY_RUN=1 …    아주 짧게: SMOKE=1 …
# 몸통:    shells/others/physical_aware/cog_method.sh
# =====================================================================================================
FRONT_METHOD=pgml_trans FRONT_MODE=offline
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_cogvideox.sh)" "$@"
