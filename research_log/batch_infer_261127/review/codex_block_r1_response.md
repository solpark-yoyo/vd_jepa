# batch 단위 나누기 Codex r1 대응
- 이어 할 때 batch 구성이 깨짐 (gen·VideoPhy) → 고침: batch = shard 목록의 고정된 묶음, 빠진 것이 하나라도 있는 batch 는 통째로 다시
  (gen 은 끝난 항목을 저장하지 않음, VideoPhy 는 같은 batch 의 줄이 뒤에 붙고 read_scored 가 마지막 줄을 씀). 시험: batch 구성에 민감한 가짜로
  항목 하나를 지우고 다시 → 끊기지 않은 실행과 같음 (test_gen_resume_reruns_partial_batch_whole), test_b8 갱신.
- gen_conf·VideoPhy 지문에 batch_size 가 없음 → 이번에는 안 넣음 (정할 것): 넣으면 지금 있는 모든 생성·평가 폴더의 이어 하기가 멈춤.
  대신 gen 머리말·open_issues 에 "비교할 영상은 같은 --batch_size" 를 적고, gen_log.csv 에 batch 열이 이미 있음. 사용자 결정 뒤 지문에 넣을 수 있음.
