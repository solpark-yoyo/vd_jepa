- `utils_local/physical_aware/b12_table.py:28` — **MAJOR**: `--verdict_ref`를 전달하지 않아 B12의 기존 `base` 판정이 `videorepa` 판정으로 바뀝니다. 동일 데이터에서 기존 기준 `예`, 현재 결과 `아니오`를 재현했습니다. **수정:** `--verdict_ref base`와 B12 판정 arm을 명시적으로 전달하세요.
- `shells/common/physical_aware/B9.sh:216` — **MAJOR**: 실제 값은 `videorepa` 대비인데 결과 문장은 `− base`로 기록하며, online/offline 헤더와 `TODO_CRITERION`도 기존 단일 arm 규칙입니다. **수정:** `pending_B9_header_edit.md`의 변경을 적용하고 출력 기준을 `d['ref']`에서 읽으세요.
- `utils_local/physical_aware/b9_table.py:188` — **MAJOR**: 유효한 PC 차이가 모두 0이면 `sign_p=NaN`을 결측으로 취급합니다. 회귀 가능한 8쌍에서도 `아니오` 대신 `판단 불가`가 되어 전체 판정까지 바뀝니다. **수정:** 유효 표본의 전부 동률은 `p=1`로 처리하고 표본 없음과 구분하세요.
- `shells/common/physical_aware/B9.sh:38`, `:97` — **MAJOR**: 생성한 latent는 `datasets/`, 학습 체크포인트·로그는 `ckpt/`에 기록하여 요청한 `workdir/` 산출물 규칙을 벗어납니다. **수정:** `DATA`와 `lora_dir()`의 출력 위치를 `workdir/` 아래로 옮기세요.
- `shells/online/physical_aware/_cfg.sh:16` — **MINOR**: `DRY_RUN=1`에서도 `mkdir -p`가 실행됩니다. `TMPDIR`가 없으면 `${HOME}/tmp` 생성 호출이 발생함을 확인했습니다. **수정:** 디렉터리 생성을 `DRY_RUN != 1` 조건으로 감싸세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)