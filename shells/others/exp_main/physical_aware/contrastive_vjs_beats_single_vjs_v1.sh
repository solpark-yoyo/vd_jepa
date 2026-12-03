#!/bin/bash
# =====================================================================================================
# Exp: B4 `아이디어 설계` contrastive (physical +, 위반 −) reward   (milestone M3)
# 상태: 아직 구현 없음. reward 연결 방식은 plan book (2-4, /ps-1st-build-idea) 에서 설계한 뒤 이 shell 의 [Run] 을 채움.
#   학습 data 는 IntPhys 2 를 쓰지 않음 (license: 평가 목적만).
# 판정 기준: 예 = contrastive reward 의 개선 폭이 더 큼
# 선행: B3
# Run:     bash shells/others/exp_main/physical_aware/contrastive_vjs_beats_single_vjs_v1.sh   (결과 workdir/exp_main/physical_aware/B4/, 요약 research_log/physical_aware/LOOP_RESULTS.md)
# Detach:  DETACH=1 bash shells/others/exp_main/physical_aware/contrastive_vjs_beats_single_vjs_v1.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../_exp.sh" || exit 2; TODO_TITLE="contrastive (physical +, 위반 −) reward"; TODO_CRITERION="예 = contrastive reward 의 개선 폭이 더 큼"
source "$(dirname "$0")/_todo.sh"
need_prev B3
die "아직 구현 없음 (plan book 뒤에 채움)" 4
