#!/bin/bash
# ours vjs_guidance (wan22) 행
# ours vjs_guidance (wan22)
# vjs_guidance (Wan2.2-TI2V-5B, online): 학습 없이 추론 중 근사 VJS gradient guidance
# =====================================================================================================
# Exp: main_results / physical_aware / ours — 원본 모델 (LoRA 없음) 로 생성 → VideoPhy · VideoPhy-2 · PhyGenBench 평가
# 목적: 추론 중 S_k 를 높이는 guidance 만으로 물리 타당성 점수가 어떻게 되는지 벤치마크별로 잰다 (벤치마크마다 자기 공식 prompt 10 개, 256×448×17, NFE 20).
# Run:     bash shells/online/exp_main/_rows/ours/vjs_guidance_wan22.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video·점수는 건너뜀)
#          값 바꾸기: GUIDE=0.2 GSTART=0.2 GEND=0.8 GEVERY=1 TOPK=3 JT=8 JS=2 GEN_BATCH=1 bash shells/online/exp_main/_rows/ours/vjs_guidance_wan22.sh   (값이 바뀌면 다른 설정 폴더)
#          점검: SMOKE=1 bash shells/online/exp_main/_rows/ours/vjs_guidance_wan22.sh   (256×448×17, NFE 2, 벤치마크마다 prompt 1 개)
# Dry-run: DRY_RUN=1 bash shells/online/exp_main/_rows/ours/vjs_guidance_wan22.sh
# 결과:    workdir/Wan2.2-TI2V-5B-Diffusers/vjs_guidance/topk=3/jT=8/js=2/guide=0.1/gstart=0.2/gend=0.8/gevery=1/
#            results/<setting>/, eval/physical_aware/<bench>/<setting>/, record/<setting>/gen/ (guide_log.csv = step 별 S_k)
#            setting = vp10_seed42_256x448x17 · vp2_10_seed42_256x448x17 · pgb10_seed42_256x448x17
# 몸통:    shells/others/physical_aware/vjs_guidance.sh
# Env:     4090 공용, conda env vd, GPU 단계마다 gpu_yield + GPU_LOCK flock
# =====================================================================================================
FRONT_MODE=online
source "$(dirname "${BASH_SOURCE[0]}")/../../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/vjs_guidance.sh)" "$@"
