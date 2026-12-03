#!/bin/bash
# =====================================================================================================
# Exp: B3 `아이디어 설계` JEPA quantity 를 LoRA reward 로 쓰기 (practical)   (milestone M2)
# 상태: 아직 구현 없음. reward 연결 방식은 plan book (2-4, /ps-1st-build-idea) 에서 설계한 뒤 이 shell 의 [Run] 을 채움.
#   학습 data 는 IntPhys 2 를 쓰지 않음 (license: 평가 목적만).
# 판정 기준: 예 = fine-tuning 후 physical plausibility 개선
# 선행: B2 (예)
# Run:     bash shells/others/exp_main/physical_aware/vjs_reward_lora_improves_phys_v1.sh   (결과 workdir/exp_main/physical_aware/B3/, 요약 research_log/physical_aware/LOOP_RESULTS.md)
# Detach:  DETACH=1 bash shells/others/exp_main/physical_aware/vjs_reward_lora_improves_phys_v1.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../_exp.sh" || exit 2; TODO_TITLE="JEPA quantity 를 LoRA reward 로 쓰기 (practical)"; TODO_CRITERION="예 = fine-tuning 후 physical plausibility 개선"
source "$(dirname "$0")/_todo.sh"
need_prev B2 must_yes
die "아직 구현 없음 (plan book 뒤에 채움)" 4
