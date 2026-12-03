- `utils_local/physical_aware/truncated_vjs.py:533` — **MAJOR** — `pair_acc`는 동점을 0.5점으로 계산하지만 McNemar 검정은 0점으로 취급해, 실제 정확도가 같아도 Top-k 우위가 유의하다고 나올 수 있음. 수정: 0·0.5·1점의 쌍별 차이를 검정하고 다중 비교를 보정하세요.
- `utils_local/physical_aware/truncated_vjs.py:105` — **MAJOR** — 입력 지문이 파일 크기와 수정 시각만 사용하므로, 내용이 바뀌어도 두 값이 같으면 `cmd_db`가 이전 결과를 그대로 사용함. 수정: 적어도 사용되는 SV 파일의 내용 해시를 재개 조건에 포함하세요.
- `utils_local/physical_aware/sgv_order.py:176` — **MAJOR** — `read_frames_used`는 실패한 score 행의 구간도 선택하지만 `read_scores`는 유한한 score만 선택하므로, 중복 기록이 있으면 VJS와 다른 구간을 VideoPhy에 전달할 수 있음. 수정: score와 frames를 동일한 유한 성공 행에서 함께 선택하고 충돌을 거부하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 0 MINOR)