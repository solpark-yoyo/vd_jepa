- **MAJOR** — `utils_local/physbench/vrepa_gen.py:281`: 기본 PIL 변환이 추론의 NaN/inf를 픽셀값으로 바꾸므로, 크기·프레임 수 검사만 통과한 실패 영상도 완료 처리됩니다. **수정:** PIL 변환 전에 latent와 디코딩된 실수 tensor의 유한성을 검사하세요.
- **MINOR** — `shells/online/physical_aware/run_B15.sh:22`: 실제 기본값은 `320×480×25`인데 헤더와 `TODO_TITLE`은 `480×720×49`의 공식 재현으로 설명합니다. **수정:** 헤더·결과 제목에 축소 조건과 재현 비교의 한계를 명시하세요.
- **MINOR** — `shells/online/physical_aware/run_B15.sh:18`: 읽어 오는 `_cfg.sh:16`이 `DRY_RUN=1`에서도 `mkdir`를 실행하여 `~/tmp`를 생성할 수 있습니다. **수정:** 디렉터리 생성을 `DRY_RUN` 검사로 감싸세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:56`: 기본 `GPU_LOCK`으로 `~/tmp/gpu4090.lock`을 열어 허용 폴더 밖에 파일을 생성하며, 부모 폴더가 없으면 실행도 실패합니다. **수정:** 관련 실행기가 공유하는 `workdir/` 내부 lock 경로로 통일하고 부모 폴더를 생성하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:45`: JSON 문자열을 직접 삽입하여 `TODO_NAME='test "B15"'`만으로도 읽을 수 없는 `B15.json`이 생성됩니다. **수정:** 모든 필드를 `json.dump`로 직렬화하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:130`: `B15_B8_EVAL=""`이면 생성하지 않는 `_per_prompt_check.json`도 결과 목록에 기록하여, 없거나 이전 실행의 파일을 가리킵니다. **수정:** 이번 실행에서 대조를 수행한 경우에만 해당 파일을 결과 목록에 넣으세요.
- **MINOR** — `utils_local/physbench/vrepa_gen.py:274`: `--upsampled 0`에서는 원래 짧은 prompt 대신 `eval_caption()`이 마침표를 제거한 평가용 caption을 생성기에 전달합니다. **수정:** 원본 짧은 prompt를 별도로 보존하여 생성 입력으로 사용하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 6 MINOR)