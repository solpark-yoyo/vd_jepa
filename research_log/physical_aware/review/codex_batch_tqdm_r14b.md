- `utils_local/physical_aware/truncated_vjs.py:277` — **MAJOR** — `motion` 기록이 비ASCII 영상 ID를 쓰는 도중 끊겨 마지막 UTF-8 문자가 잘리면, 재실행 시 `UnicodeDecodeError`가 발생해 이어서 실행할 수 없다. **수정:** 마지막 불완전 바이트 행을 복구하거나 버린 뒤 유효한 행을 읽는다.
- `utils_local/physical_aware/truncated_vjs.py:292` — **MAJOR** — 재개 여부는 전체 `id`로 확인하지만 결과는 `stem`별 마지막 행으로 읽으므로, 같은 출력에 `x/a.mp4`와 `y/a.mp4`를 차례로 기록한 뒤 `x/a.mp4`를 재개하면 다른 영상의 값을 확인하고 성공할 수 있다. 이후 `db`는 이 이름 충돌을 감지해 중단한다. **수정:** 현재 `id`, `src`, `max_side`가 일치하는 행만 결과로 사용한다.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 0 MINOR)