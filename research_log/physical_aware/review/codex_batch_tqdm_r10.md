- `utils_local/physical_aware/truncated_vjs.py:548` — **MAJOR**: 상수가 된 bootstrap 표본을 버린 뒤 유효 횟수가 적어도 CI와 p값을 산출합니다. 예를 들어 PC가 영상 10개 중 하나만 다르면 약 35%가 버려져 조건부 분포로 검정합니다. **수정:** 유효 반복 비율 기준을 정하고 미달하면 CI와 p값을 내지 마세요.
- `workdir/_tmp/staging_leading_sgv_261127/apply.sh:49` — **MAJOR**: 적용 전에 이미 사본과 같은 파일은 백업 없이 건너뛸 수 있는데, rollback은 백업이 없는 파일을 무시하고 나머지만 복구한 뒤 완료하므로 신·구 코드가 섞일 수 있습니다. **수정:** 복구 전 사본 상태인 모든 파일의 유효한 `BASE` 백업을 확인하고 없으면 중단하세요.
- `shells/others/physical_aware/truncated_vjs_body.sh:29` — **MINOR**: `TV_DBS`에 `gen`이 이미 있고 `TV_GEN_SCORES`도 설정되면 `gen`을 다시 추가해 최종 표의 해당 DB 행이 중복됩니다. **수정:** 추가 전에 포함 여부를 검사하거나 DB 목록을 중복 제거하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)