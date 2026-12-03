#!/bin/bash
# baseline physvid (wan21) 행
# baseline physvid (wan21)
# physvid (Wan2.1-T2V-1.3B, offline): PhysVid (CVPR 2026) 공개 ckpt 를 공식 설정 (480×832×81, 50 step, CFG 6, 16 fps) 으로 생성 → VideoPhy·VideoPhy-2 평가 (학습 없음)
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — 표 (make_full_table_wan21.sh) 의 PhysVid 행
# Run:     bash shells/offline/exp_main/_rows/baselines/physvid_wan21.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/baselines/physvid_wan21.sh
# 값:      EVAL_SET (기본 vp344) EVAL_SEED GEN_BATCH VP_BATCH   몸통: shells/others/physical_aware/physvid.sh
# 결과:    workdir/Wan2.1-T2V-1.3B-Diffusers/physvid/{results,eval/physical_aware/{videophy,videophy2},record}/<setting>/
# =====================================================================================================
FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/physvid.sh)" "$@"
