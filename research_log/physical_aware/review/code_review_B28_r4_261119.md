- **MAJOR** — `utils_local/physical_aware/b28_triplets.py:160`: VideoPhy PC를 영상 이름만으로 연결하여, B20 영상을 재생성해도 이전 영상의 PC로 일치율·p를 계산할 수 있습니다. **수정:** B21의 영상 지문을 현재 영상과 대조하고 불일치·지문 누락 시 중단하세요.
- **MAJOR** — `utils_local/physical_aware/b5_metrics.py:83`: `file_fp`는 크기와 앞뒤 1 MiB만 검사하므로, 2 MiB 초과 영상의 중간 내용만 바뀌면 이전 `u_mag`를 재사용하여 DB 필터가 틀어집니다. **수정:** 영상 전체 SHA-256을 사용하고 기존 부분 지문 캐시는 재계산하세요.
- **MINOR** — `utils_local/physical_aware/b5_metrics.py:239`: `metrics.jsonl`에 직접 append하여 `tmp → rename` 요구를 충족하지 않으며, 중단 시 부분행이 남습니다. **수정:** 영상별 결과를 원자적으로 확정하고 최종 JSONL도 임시 파일에서 교체하세요.
- **MINOR** — `utils_local/physical_aware/b5_metrics.py:201`: 설정 검사보다 `repair_tail`이 먼저 실행되어, 다른 `max_frames`로 실행했다가 거절되더라도 기존 결과 파일이 잘립니다. **수정:** 설정 일치를 확인한 뒤에만 복구·쓰기 작업을 수행하세요.
- **MINOR** — `shells/others/physical_aware/_stage.sh:45`: 자식 단계가 SIGKILL로 종료되면 반환값 `137`을 처리하지 않아 요청한 `"중단"` 대신 `"실패"`로 기록합니다. **수정:** `137`도 신호 중단으로 분류하세요.
- **MINOR** — `shells/others/physical_aware/B28.sh:31`: 요약 경로를 `<N>/m…_u…`로 직접 확장하여 지정된 `<k=v>/eval/physical_aware/<bench>/<N>` 구조와 helper 전용 조립 규칙을 벗어납니다. **수정:** 설정을 `k=v` 레벨에 배치하고 전체 경로를 공용 helper에서 생성하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 4 MINOR)