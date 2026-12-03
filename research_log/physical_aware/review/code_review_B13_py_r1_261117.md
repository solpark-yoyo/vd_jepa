- **MAJOR** — `shells/common/physical_aware/B13.sh:36`: `B13_ARM=baseline`도 허용되어 기존 B9 baseline 영상과 생성 메타데이터를 덮어씁니다. **수정:** 기존 비-B13 arm과 충돌하는 이름 및 `.`·`..`를 쓰기 전에 거부하세요.
- **MAJOR** — `shells/common/physical_aware/B13.sh:128`: `B13_VJS=0` 또는 `E_VP2=0`으로 필수 평가를 생략해도 `finish "예"`를 기록하여 shell 헤더의 완료 기준과 불일치합니다. **수정:** 필수 평가별 완료·유효 점수 수를 확인한 경우에만 `예`를 기록하세요.
- **MAJOR** — `utils_local/physical_aware/wmreward_bon.py:348`: 입력 `candidates.csv`에서 특정 slot의 후보가 빠져도 남은 후보로 선택하고 성공합니다. 재현에서는 slot별 후보가 3개·2개인데 요약은 `n_cand=3`이었습니다. **수정:** 계획된 N에 대해 모든 slot의 `cand_k`가 중복 없이 `range(N)`인지 먼저 검증하세요.
- **MAJOR** — `utils_local/physical_aware/wmreward_bon.py:281`: 개행만 빠진 정상 JSON을 먼저 완료로 읽은 뒤 `trim_partial()`로 삭제합니다. 다른 미완료 후보가 있으면 삭제된 점수를 재계산하지 않고 성공하여 다음 `select`가 실패합니다. **수정:** 마지막 줄 복구를 `read_jsonl()`과 `todo` 계산 전에 수행하세요.
- **MINOR** — `shells/online/physical_aware/_cfg.sh:16`: `DRY_RUN=1`에서도 `mkdir`를 실행하며, 기본 임시 디렉터리와 23행의 `GPU_LOCK`이 `workdir/` 밖인 `${HOME}/tmp`를 사용합니다. **수정:** 임시·잠금 경로를 `workdir/` 아래로 옮기고 생성 작업에 `DRY_RUN` 조건을 적용하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)