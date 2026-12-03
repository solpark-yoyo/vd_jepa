#!/bin/bash
# B3·B4 자리 (online·offline 공통): code 가 아직 없음 → 설계 대기 (exit 3). vjs_reward_lora_improves_phys.sh·contrastive_vjs_beats_single_vjs.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION 을 정하고 source.
#   설계 (reward 연결 방식, 학습 data — IntPhys 2 는 CC BY-NC 라 학습에 쓰지 않음) 가 정해지면 이 파일 대신 B3.sh·B4.sh 몸통을 만든다.
#   결과 파일은 쓰지 않는다 (DRY_RUN 과 같게 아무것도 만들지 않음).
echo "[${TODO_ID}] (${MODE}) ${TODO_TITLE}: 설계 대기 — 아직 code 가 없음 (plan book 에서 reward 연결 방식을 정한 뒤 shells/others/physical_aware/${TODO_ID}.sh 로 채움)" >&2
exit 3
