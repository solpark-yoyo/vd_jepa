- `utils_local/check/migrate_workdir_261118.py:690` — **MAJOR**: `copy` 후처리와 708행의 `lineedit`가 충돌로 건너뛴 기존 파일도 수정하여 “덮어쓰기 없음”을 위반합니다. **수정:** 실제 복사·이동에 성공한 파일만 후처리 대상으로 추적하세요.
- `utils_local/check/migrate_workdir_261118.py:469` — **MAJOR**: 계획 내부에서 목적지가 겹치면 나중 항목의 `skip` 때문에 먼저 정상 이동한 파일까지 경로 치환에서 제외됩니다. **수정:** 기존 목적지 충돌과 계획 내부 충돌을 구분하고, 이동에 성공한 파일은 치환하세요.
- `utils_local/check/migrate_workdir_261118.py:623` — **MAJOR**: 완료 후에도 저장된 계획을 무조건 재사용하므로 새 항목과 후속 `MOVE_CKPT_REF=1`이 무시되며, 재개 옵션에 따라 캐시 이동과 checkpoint 참조 갱신이 불일치합니다. **수정:** state에 ROOT·옵션·완료 여부를 저장·검증하고 완료 후에는 새 계획을 생성하세요.
- `utils_local/check/migrate_workdir_261118.py:528` — **MAJOR**: `lora_map()`이 모든 checkpoint seed에 `seed0/train_settings.txt`를 사용하여 `seed=1`도 `seed=0` 결과에 연결합니다. **수정:** 현재 `sd`에 해당하는 설정 파일을 읽고 seed 일치를 검증하세요.
- `utils_local/check/migrate_workdir_261118.py:697` — **MAJOR**: `MOVE_CKPT_REF=1`이면 `ckpt/lora_ckpt/**/*.json` 원본을 수정하여 지정된 쓰기 범위인 `workdir/`·`research_log/`를 벗어납니다. **수정:** checkpoint 원본 갱신을 분리하고 허용 범위 안의 사본만 수정하세요.
- `utils_local/check/migrate_workdir_261118.py:617` — **MAJOR**: `--log_dir`에 경계 검사가 없어 계획·상태·백업을 `research_log/` 밖에 생성하거나 덮어쓸 수 있습니다. **수정:** 실제 경로를 정규화하여 ROOT의 `research_log/` 내부인지 검증하세요.
- `utils_local/check/migrate_workdir_261118.py:660` — **MINOR**: `DRY_RUN=1`도 두 TSV를 생성·덮어씁니다. 헤더에 명시되어 있지만 요청한 무쓰기 기준에는 어긋납니다. **수정:** dry-run은 stdout만 사용하고 파일 저장은 별도 명시 옵션으로 분리하세요.
- `utils_local/common/wd_layout.py:199` — **MINOR**: Python CLI는 `seed=0 seed=1`을 마지막 값으로 조용히 덮어쓰지만 shell은 중복 오류를 반환합니다. **수정:** `dict` 변환 전에 중복 key를 검사하세요.
- `utils_local/check/tests/common/test_migrate_workdir_261118.py:99` — **MINOR**: 중단 주입이 이동 전 미리보기의 `rewrite_text()`에서 발생해 실제 이동 후 재개를 검증하지 않습니다. **수정:** 파일 이동과 state 저장 이후에 중단을 주입하고, 재실행 전에 중간 상태를 확인하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 3 MINOR)