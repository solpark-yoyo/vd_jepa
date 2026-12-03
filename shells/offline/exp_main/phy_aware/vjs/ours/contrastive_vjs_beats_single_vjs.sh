#!/bin/bash
# contrastive VJS reward LoRA (B4)
# B4: contrastive VJS reward LoRA
# =====================================================================================================
# Exp: B4 (offline) `아이디어 설계` contrastive reward = score(v) − score(time-shuffle v) 로 LoRA fine-tuning (B3 code 재사용)
# 목적: 물리 위반 짝 (frame 순서를 섞은 판) 과의 차이를 reward 로 써서 B3 보다 개선 폭이 큰지 보고자 한다.
# 판정 기준: 예 = LoRA 뒤 contrastive reward 가 오름 (평균 delta > 0, 부호 검정 p<0.05); B3 와 개선 폭 비교는 before_after.json
# 선행: B3 (gen_before 와 before score 를 같이 씀), B2 (예; 시험은 FORCE=1)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/contrastive_vjs_beats_single_vjs.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video·step 은 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/contrastive_vjs_beats_single_vjs.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 값:      shells/offline/physical_aware/_cfg.sh   몸통: shells/others/physical_aware/vjs_reward_lora_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B4/   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     image vd-jepa:h100, H100 80GB 1 장. Wan2.2-TI2V-5B 를 ckpt/original_ckpt/ 에 (또는 WAN_CKPT=…). 값은 _cfg.sh (4 prompt × 8 seed, 480×832×49, LoRA 200 step)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="contrastive (physical +, 위반 −) reward"; TODO_CRITERION="예 = LoRA 뒤 contrastive reward 가 오름 (평균 delta > 0, 부호 검정 p<0.05); B3 와 개선 폭 비교는 before_after.json"; REWARD=contrastive
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_reward_lora_body.sh)" || exit 2
