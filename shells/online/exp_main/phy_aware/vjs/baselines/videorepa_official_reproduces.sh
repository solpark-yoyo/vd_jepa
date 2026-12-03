#!/bin/bash
# VideoREPA 바탕 모델 (CogVideoX-5B) · 작가 공개 VideoREPA_5B LoRA 를 공식 inference 그대로 생성·평가 (B15)
# =====================================================================================================
# Exp: B15 (online) VideoREPA 공식 inference (inference/generate.py: 480×720×49, 50 step, guidance 6 dynamic CFG, DPM trailing, seed 42, 긴 prompt)
#      로 CogVideoX-5B 와 CogVideoX-5B + VideoREPA_5B LoRA (HF aHapBean/VideoREPA) 영상을 VideoPhy prompt 10 개 (B2c_vp10 과 같은 prompt) 로 생성,
#      VideoPhy·VideoPhy-2 (VideoREPA 공식 평가) 로 매기고 같은 prompt 의 작가 공개 영상 점수와 나란히 비교
# 목적: 우리 환경 (4090, diffusers 0.35) 에서 작가 결과 재현 확인 — 논문 평가 그대로, 우리 metric 추가 없음
# 판정 기준: 표만 (VideoREPA 표 4 열: VideoPhy SA·PC 점수 ≥0.5 %, VideoPhy-2 SA·PC 점수 ≥4 %; VideoPhy-2 는 VideoPhy prompt 로 매긴 참고)
# 선행: examples/assets/physical_aware/prompts_vp10.txt (prompt 목록 = 옛 B2c_vp10/record/prompts_vp10.txt 사본), workdir/_analysis/physical_aware/B8_ref/eval (작가 영상 점수; B15_B8_EVAL="" 로 끔) (ckpt: original_ckpt/ours/CogVideoX-5b, baselines/videorepa/released/VideoREPA_5B, evaluator/phyeval/*; 작가 영상 examples/assets/videorepa_reference)
# Run:     bash shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh   Dry-run: DRY_RUN=1 …
# 결과:    (workdir 규칙 2026-11-18, shells/others/_paths.sh) workdir/CogVideoX-5b/<method>/{results/<setting>/, eval/physical_aware/{videophy,videophy2}/<setting>/,
#          record/<setting>/ (timing.csv·gen_conf.json·captions.csv·videophy/)}, method = baseline · videorepa_released · *_authors_videos,
#          표 workdir/CogVideoX-5b/_tables/physical_aware/videophy/<setting>/B15/{B15_table.*, B15_per_prompt.*}, 판정·log workdir/CogVideoX-5b/_runs/physical_aware/B15/
# Env:     4090 공용, conda env vd, GPU 단계는 GPU_LOCK (~/tmp/gpu4090.lock) flock. 24 GB 에 맞추려 model CPU offload + VAE slicing·tiling
# =====================================================================================================
export B15_H="${B15_H-384}" B15_W="${B15_W-576}" B15_T="${B15_T-25}" B15_STEPS="${B15_STEPS-}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VideoREPA 바탕 모델 공식 재현}"; TODO_TITLE="CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (${B15_H:-480}×${B15_W:-720}×${B15_T:-49}) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님)"
TODO_CRITERION="표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)"
source "${_R}/shells/others/_paths.sh"
export B15_PROMPTS="${B15_PROMPTS:-${_R}/examples/assets/physical_aware/prompts_vp10.txt}" B15_LIMIT="${B15_LIMIT-0}"
# online 은 해상도를 줄임 (사용자 2026-11-17 "online 만 줄이자"): 288×432×25 frame (B16 online 과 같은 2:3), 50 step. 공식 해상도 재현은 offline videorepa_official_reproduces.sh (vp344, 480×720×49).
export B15_SETTING="${B15_SETTING:-$(wd_setting vp10 42 1 "${B15_H:-480}x${B15_W:-720}x${B15_T:-49}")}" B15_BATCH="${B15_BATCH:-1}" B15_OFFLOAD="${B15_OFFLOAD:-model}"
export B15_VP_BATCH="${B15_VP_BATCH:-4}" B15_VP2="${B15_VP2:-1}" B15_VP_CHUNK="${B15_VP_CHUNK:-5}"
source "$(wd_shell common/physical_aware/videorepa_official_body.sh)" || exit 2
