- **MAJOR** — `utils_local/physical_aware/b24_bon.py:117`: WMReward 점수 검증이 앞·뒤 1 MiB만 해시하는 `file_fp`에 의존합니다. VJS 지문 생성 전에 영상 중간 내용만 같은 크기로 바뀌면 옛 `surprise`를 새 영상의 점수로 받아들입니다(메모리 재현 확인). **수정:** WMReward 측정 시 영상 전체 SHA-256을 저장하고 재사용 전에 검증하세요.
- **MINOR** — `shells/others/physical_aware/B24.sh:48`: `DRY_RUN`에서는 `WAN_SHA=dry`가 되어, 실제 실행의 `b24_cond.txt`가 존재하면 동일 설정도 `cond_guard`에서 충돌하여 미리보기가 실패합니다. **수정:** `DRY_RUN`에서도 실제 지문을 쓰기 없이 구하거나, checkpoint 지문 비교만 별도로 처리하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 1 MINOR)