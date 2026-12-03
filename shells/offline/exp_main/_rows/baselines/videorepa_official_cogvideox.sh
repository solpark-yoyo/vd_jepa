#!/bin/bash
# baseline videorepa_official (cogvideox) 행
# baseline videorepa_official (cogvideox)
# VideoREPA 공식 ckpt (CogVideoX-5B + 공개 VideoREPA-5B LoRA) 를 공식 설정 그대로 생성 → VideoPhy 평가 (offline 서버용, 학습 없음)
# =====================================================================================================
# Exp: main_results / physical_aware / baselines — VideoREPA 공식 결과 재현
# 설정 (VideoREPA inference/generate.py · scripts/infer_videorepa_5b_lora.sh 와 같음, 이 shell 은 값을 바꿀 수 없음):
#      480×720×49, 50 step, CFG 6 (dynamic), CogVideoX DPM (trailing), 8 fps, LoRA r 128 · α 64 (scale 0.5), 긴 prompt (--upsampled), VideoPhy 344 prompt, seed 42
# 입력: ckpt/original_ckpt/ours/CogVideoX-5b, ckpt/original_ckpt/baselines/videorepa/released/VideoREPA_5B
# 평가: VideoPhy SA · PC (VideoPhy 344 prompt 의 공식 caption)
# Run:     bash shells/offline/exp_main/_rows/baselines/videorepa_official_cogvideox.sh   (ROOT 에서; 끊기면 같은 명령, 끝난 video·점수는 건너뜀)
# Dry-run: DRY_RUN=1 bash shells/offline/exp_main/_rows/baselines/videorepa_official_cogvideox.sh
# 결과:    workdir/CogVideoX-5b/videorepa_released/{results,eval/physical_aware/videophy,record}/vp344_seed42_480x720x49/
# 몸통:    shells/others/physical_aware/_front_cogvideox.sh → shells/offline/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh
# =====================================================================================================
for _k in H W T PROMPTS SMOKE B15_H B15_W B15_T B15_STEPS B15_LIMIT B15_PROMPTS B15_SETTING B15_ARMS B15_BASE_CKPT B15_LORA_DIR B15_VIDEOPHY_CKPT; do
  [[ -z "${!_k:-}" ]] || { echo "[videorepa_official] ${_k}=${!_k}: 공식 설정 shell 이라 값을 바꿀 수 없음" >&2; exit 2; }
done
[[ "${EVAL_SET:-vp344}" == vp344 && "${EVAL_SEED:-42}" == 42 ]] || { echo "[videorepa_official] EVAL_SET=vp344 · EVAL_SEED=42 만 (공식 설정)" >&2; exit 2; }
EVAL_SET=vp344; FRONT_METHOD=videorepa_released FRONT_MODE=offline
source "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)/others/_paths.sh"
source "$(wd_shell common/physical_aware/_front_cogvideox.sh)" "$@"
