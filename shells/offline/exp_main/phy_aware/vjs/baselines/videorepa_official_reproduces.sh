#!/bin/bash
# VideoREPA 바탕 모델 공식 재현 (B15)
# B15 (offline): VideoREPA 바탕 모델 · 작가 공개 VideoREPA_5B LoRA 공식 inference 생성·평가 — VideoPhy 전체 344 prompt (LIMIT 0)
# =====================================================================================================
# Exp·목적·판정 기준: shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh 와 같음. 여기는 prompt = VideoREPA 공식 inference/videophy.txt 전체 (344).
# Run:     bash shells/offline/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh   (DETACH=1 · DRY_RUN=1)   몸통: shells/others/physical_aware/videorepa_official_body.sh (wd_shell)
# 결과:    workdir/CogVideoX-5b/<method>/{results,eval/physical_aware/{videophy,videophy2},record}/vp344_seed42_<HxWxT>/, 표 workdir/CogVideoX-5b/_tables/physical_aware/videophy/<setting>/B15/
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VideoREPA 바탕 모델 공식 재현}"; TODO_TITLE="CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 생성 → VideoPhy·VideoPhy-2 (작가 영상과 같은 prompt 비교)"
TODO_CRITERION="표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
_R="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../../../.." && pwd -P)"
source "${_R}/shells/others/_paths.sh"
export B15_PROMPTS="${B15_PROMPTS:-${_R}/utils_local/third_party/VideoREPA/inference/videophy.txt}" B15_LIMIT="${B15_LIMIT-0}"
export B15_SETTING="${B15_SETTING:-$(wd_setting vp344 42 1 "${B15_H:-480}x${B15_W:-720}x${B15_T:-49}")}" B15_BATCH="${B15_BATCH:-1}" B15_OFFLOAD="${B15_OFFLOAD:-none}"   # H100 (80 GB): 공식 pipe.to("cuda") 그대로; 24 GB 면 B15_OFFLOAD=model
export B15_B8_EVAL="${B15_B8_EVAL-}"   # offline 서버에는 online B8_ref 가 없음 → 대조 안 함 (있으면 경로 지정)
export B15_VP_BATCH="${B15_VP_BATCH:-8}" B15_VP2="${B15_VP2:-1}" B15_VP_CHUNK="${B15_VP_CHUNK:-50}"
source "$(wd_shell common/physical_aware/videorepa_official_body.sh)" || exit 2
