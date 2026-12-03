#!/bin/bash
# VJS LoRA 영상 PGML 평가 (B5)
# B5: VJS LoRA 영상 PGML 평가
# =====================================================================================================
# Exp: B5 (offline) `검증 실험` VJS-LoRA (JEPA-SCORE reward LoRA, B3 code) 가 생성 video 를 바꾸는지 PGML 식 지표로
# 목적: B3 의 JEPA-SCORE reward-weighted LoRA 를 의미 있는 크기로 학습하고, 학습에 안 쓴 prompt 에서 base 와 같은 seed 짝으로
#       JEPA-SCORE · LPMC/PGML translation · 움직임 크기 · CLIP Temporal/text 가 달라지는지 잰다.
# 판정 기준: 예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (다중 비교 보정 없음, 방향은 표에)
# 선행: 없음 (B2 의 reward_sign 이 있으면 씀, 없으면 +1)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_lora_improves_pgml_metrics.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video·step 은 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_lora_improves_pgml_metrics.sh   Dry-run: DRY_RUN=1 …
# 값:      shells/offline/physical_aware/_cfg.sh (B5_*)   몸통: shells/others/physical_aware/vjs_lora_pgml_eval_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B5/   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     image vd-jepa:h100, H100 80GB 1 장. Wan2.2-TI2V-5B 를 ckpt/original_ckpt/ 에 (또는 WAN_CKPT=…). 값은 _cfg.sh (학습 8 prompt × seed 8, LoRA 200 step; 평가 10 prompt × seed 2; 480×832×49, NFE 50)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="VJS-LoRA 가 생성 video 를 바꾸는가 (PGML 식 지표)"; TODO_CRITERION="예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (보정 없음)"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_lora_pgml_eval_body.sh)" || exit 2
