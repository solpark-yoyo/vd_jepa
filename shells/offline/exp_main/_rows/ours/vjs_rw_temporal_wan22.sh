#!/bin/bash
# ours vjs_rw_temporal (wan22) 행
# ours vjs_rw_temporal (wan22)
# vjs_rw_temporal (Wan2.2-TI2V-5B, offline): VJS − VJS(frame shuffle) 가중 flow matching LoRA (code 이름 vjs_rw_contrastive)
# =====================================================================================================
# Exp: main_results / physical_aware / ours — method 하나를 학습 → 생성 → VideoPhy·VideoPhy-2 평가까지 (owner 2026-11-18 shell 구조)
# 목적: 표 (make_full_table_wan22.sh) 의 vjs_rw_temporal 행을 만듦. 판정은 표에서 (우리 arm − VideoREPA).
# Run:     bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan22.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 step·video 는 건너뜀)
#          값 바꾸기 = 짧은 이름 환경변수, 예: LR=5e-5 STEPS=80 SEED=1 EVAL_SET=vp344 bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan22.sh
#          (짧은 이름·기본값: shells/others/physical_aware/_front_wan.sh 머리말; 값이 바뀌면 다른 설정 폴더)
# Detach:  DETACH=1 bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan22.sh      Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/ours/vjs_rw_temporal_wan22.sh
# 결과:    workdir/Wan2.2-TI2V-5B-Diffusers/vjs_rw_temporal/res=480x832x97/clips=all/steps=200/lr=1e-4/rank=16/batch=1/jT=16/js=6/beta=1.0/sign=1/group=all/seed=0/
#            results/vp344_seed42_480x832x97/, eval/physical_aware/{videophy,videophy2}/vp344_seed42_480x832x97/, record/vp344_seed42_480x832x97/, eval/train/, record/train/
#          실행 단위 (판정 json·log·stage 시간): workdir/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_rw_temporal/
# 몸통:    shells/others/physical_aware/lora_loss_arms_body.sh (arm 하나, 표는 건너뜀)
# Env:     image vd-jepa:h100, H100 80GB (4090 에서는 DRY_RUN 만)
# =====================================================================================================
FRONT_METHOD=vjs_rw_temporal; FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_wan.sh)" "$@"
