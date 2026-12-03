#!/bin/bash
# baseline pgml_trans (wan21) 행
# baseline pgml_trans (wan21)
# pgml_trans (Wan2.1-T2V-1.3B, offline): L_FM + λ·PGML translation LoRA
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — method 하나를 학습 → 생성 → VideoPhy·VideoPhy-2 평가까지
# Run:     bash shells/offline/exp_main/_rows/baselines/pgml_trans_wan21.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/baselines/pgml_trans_wan21.sh      Detach: DETACH=1 …
# 값·기본: shells/others/physical_aware/_wan21_env.sh, _front_wan.sh 머리말   표: make_full_table_wan21.sh
# 결과:    workdir/Wan2.1-T2V-1.3B-Diffusers/pgml_trans/…
# =====================================================================================================
FRONT_METHOD=pgml_trans; FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/_wan21_env.sh)"
source "$(wd_shell common/physical_aware/_front_wan.sh)" "$@"
