#!/bin/bash
# baseline wmreward (wan22) 행
# baseline wmreward (wan22)
# wmreward (Wan2.2-TI2V-5B, offline): WMReward V-JEPA 2 surprise Best-of-N (학습 없음; 같은 setting 의 baseline 생성이 먼저)
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — method 하나를 학습 → 생성 → VideoPhy·VideoPhy-2 평가까지 (owner 2026-11-18 shell 구조)
# 목적: 표 (make_full_table_wan22.sh) 의 wmreward 행을 만듦. 판정은 표에서 (우리 arm − VideoREPA).
# Run:     bash shells/offline/exp_main/_rows/baselines/wmreward_wan22.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 step·video 는 건너뜀)
#          값 바꾸기 = 짧은 이름 환경변수, 예: LR=5e-5 STEPS=80 SEED=1 EVAL_SET=vp344 bash shells/offline/exp_main/_rows/baselines/wmreward_wan22.sh
#          (짧은 이름·기본값: shells/others/physical_aware/_front_wan.sh 머리말; 값이 바뀌면 다른 설정 폴더)
# Detach:  DETACH=1 bash shells/offline/exp_main/_rows/baselines/wmreward_wan22.sh      Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/baselines/wmreward_wan22.sh
# 결과:    workdir/Wan2.2-TI2V-5B-Diffusers/wmreward/ncand=4/
#            results/vp344_seed42_480x832x97/, eval/physical_aware/{videophy,videophy2}/vp344_seed42_480x832x97/, record/vp344_seed42_480x832x97/
#          실행 단위 (판정 json·log·stage 시간): workdir/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/wmreward/
# 몸통:    shells/others/physical_aware/wmreward_bon_body.sh (arm 하나, 표는 건너뜀)
# Env:     image vd-jepa:h100, H100 80GB (4090 에서는 DRY_RUN 만)
# =====================================================================================================
FRONT_METHOD=wmreward; FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_wan.sh)" "$@"
