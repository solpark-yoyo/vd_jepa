#!/bin/bash
# baseline pgml (cogvideox) 행
# baseline pgml (cogvideox)
# pgml (CogVideoX-5B, offline): L_FM + λ·PGML
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — 학습 → VideoREPA 공식 inference 생성 → VideoPhy
# Run:     bash shells/offline/exp_main/_rows/baselines/pgml_cogvideox.sh    Dry-run: DRY_RUN=1 …    아주 짧게: SMOKE=1 …
# 몸통:    shells/others/physical_aware/cog_method.sh
# =====================================================================================================
FRONT_METHOD=pgml FRONT_MODE=offline
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_cogvideox.sh)" "$@"
