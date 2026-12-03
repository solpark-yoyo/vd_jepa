- **MAJOR** — `utils_local/physical_aware/wmreward_bon.py:256`: `condition.json`이 없어도 기존 점수를 재사용하고 현재 scorer 조건을 새로 기록하여, 다른 조건의 점수가 섞일 수 있습니다. **수정:** 기존 점수가 있으면 조건 파일을 필수로 검증하고, 없으면 재사용을 거부하세요.
- **MAJOR** — `utils_local/physical_aware/wmreward_bon.py:447`: 같은 영상에 이전 유효 기록과 최신 NaN 기록이 있으면 `check`가 성공합니다(모의 실행 재현); 마지막 기록을 사용하는 `b9_table`과 완료 판정이 달라집니다. **수정:** `read_done`으로 영상별 마지막 기록을 선택한 뒤 유한성을 검사하세요.
- **MINOR** — `utils_local/physical_aware/wmreward_bon.py:393`: `--selection` 경로에 `.csv`가 없으면 JSON 요약이 방금 쓴 선택 CSV를 덮어쓰며, 상위 폴더의 `.csv`도 치환합니다. **수정:** 출력 확장자를 검증하고 파일명 suffix만 변경하여 별도 JSON 경로를 만드세요.
- **MINOR** — `shells/online/physical_aware/_cfg.sh:16` (`test_b13.py:116`에서 호출): `DRY_RUN=1`에도 `mkdir`가 실행되어 `${HOME}/tmp` 등 `workdir/` 밖에 디렉터리를 만들 수 있으며, 테스트는 쓰기 여부를 검사하지 않습니다. **수정:** 디렉터리 생성을 DRY_RUN 조건으로 차단하고 무쓰기 검증을 추가하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 2 MINOR)