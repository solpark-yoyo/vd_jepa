- **MAJOR** — `shells/common/physical_aware/B15.sh:21`, `shells/online/physical_aware/run_B15.sh:21`: 헤더는 “선행 없음”이지만 `B2c_vp10` prompt 파일과 `B8_ref` 평가 CSV가 필수라 최초 실행이 실패합니다. **수정:** prompt 목록을 독립적으로 제공하고 `B8_ref` 대조는 명시적으로 지정했을 때만 수행하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:45`: JSON 문자열을 직접 조립하여 `TODO_NAME`에 `"`가 포함되면 잘못된 `B15.json`을 저장하고도 성공 처리합니다. **수정:** 모든 필드를 `json.dump`로 직렬화하세요.
- **MINOR** — `shells/online/physical_aware/run_B15.sh:19`: 불러오는 `_cfg.sh:16`이 `DRY_RUN=1`에서도 `mkdir -p`를 실행하여 `/tmp` 또는 `${HOME}/tmp`에 디렉터리를 만들 수 있습니다. **수정:** 디렉터리 생성에 `DRY_RUN` 검사를 추가하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:56`: 기본 `GPU_LOCK`으로 `${HOME}/tmp/gpu4090.lock`을 사용하여 `workdir/` 밖에 잠금 파일을 생성합니다. **수정:** 공유 잠금 경로를 허용된 `workdir/` 내부로 옮기고 관련 실행기에서도 동일한 경로를 사용하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 3 MINOR)