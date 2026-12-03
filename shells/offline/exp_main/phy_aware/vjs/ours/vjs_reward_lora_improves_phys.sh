#!/bin/bash
# VJS 가중 reward LoRA (B3)
# B3: VJS 가중 reward LoRA
# =====================================================================================================
# Exp: B3 (offline) `아이디어 설계` JEPA-SCORE 를 reward 로 한 LoRA fine-tuning (reward-weighted flow matching, Wan2.2-TI2V-5B)
# 목적: JEPA quantity 를 reward 로 써서 생성 video 의 physical plausibility (JEPA-SCORE) 를 높이고자 한다.
# 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
# 선행: B2 (예; 시험은 FORCE=1)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_reward_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video·step 은 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_reward_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 값:      shells/offline/physical_aware/_cfg.sh   몸통: shells/others/physical_aware/vjs_reward_lora_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B3/   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     image vd-jepa:h100, H100 80GB 1 장. Wan2.2-TI2V-5B 를 ckpt/original_ckpt/ 에 (또는 WAN_CKPT=…). 값은 _cfg.sh (4 prompt × 8 seed, 480×832×49, LoRA 200 step)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="JEPA quantity 를 LoRA reward 로 쓰기 (practical)"; TODO_CRITERION="예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)"; REWARD=score
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_reward_lora_body.sh)" || exit 2
