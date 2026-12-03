#!/bin/bash
# baseline videorepa (cogvideox) 행
# baseline videorepa (cogvideox)
# videorepa (CogVideoX-5b, online) — VideoREPA TRD loss 로 LoRA 재학습 (공식 기본 VideoMAEv2·layer 18·ds 3·coef 0.5·margin 0.1) → 생성 → 평가
# =====================================================================================================
# 한 method 를 끝까지 (학습 → inference → 평가). 논리는 몸통 (B16) 에만, 이 shell 은 값만 정함 (shells/others/physical_aware/_front_cogvideox.sh).
# 값 (환경변수 key=value, 안 주면 기본): online 기본: 384×576×25, OpenVid clip 8, 40 step, 평가 vp10 (VideoPhy 10 prompt) seed 42
#   평가 key: EVAL_SET (vp10|vp344|vpfirst<N>, 그 밖은 PROMPTS=<파일>) EVAL_SEED H W T
#   학습 key: LR STEPS CLIPS BATCH SEED RANK ALPHA WARMUP · method key: LAYER DS COEF MARGIN
# Run:     bash shells/online/exp_main/_rows/baselines/videorepa_cogvideox.sh            Detach: DETACH=1 …     Dry-run: DRY_RUN=1 …   (끊기면 같은 명령으로 이어서)
#          예: LR=5e-5 STEPS=80 DRY_RUN=1 bash shells/online/exp_main/_rows/baselines/videorepa_cogvideox.sh
# 결과:    workdir/CogVideoX-5b/videorepa/<k=v>/…/seed=S/{results,eval/physical_aware/{videophy,videophy2},record}/<setting>/
#          판정·log workdir/CogVideoX-5b/_runs/physical_aware/videorepa_cogvideox/   비교 표: shells/online/exp_main/_all/make_full_table_cogvideox.sh
# =====================================================================================================
FRONT_METHOD=videorepa FRONT_MODE=online
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_cogvideox.sh)" "$@"
