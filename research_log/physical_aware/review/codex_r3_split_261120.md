- **MAJOR** — `shells/others/physical_aware/_todo.sh:72`: 결과 JSON 저장이나 `mv`가 실패해도 `[Done]`과 종료 코드 0을 반환합니다. **수정:** 저장 실패 시 즉시 비정상 종료하고 성공 기록을 남기지 마세요.
- **MAJOR** — `utils_local/check/split_vs_shells_261120.py:140`, `utils_local/check/exp_keys_261120.py:126`: `--apply`에 실행 중인 작업 검사가 없어, 사용자 확정 조건을 위반합니다. **수정:** 첫 쓰기 전에 공통 `busy(root)` 검사를 적용하세요.
- **MAJOR** — `utils_local/check/rename_shells_261120.py:256`: `ids` 적용 후 `${HERE}/../run_B1.sh`·`run_B2.sh` 호출이 남아, 이름이 바뀐 online 진입 shell이 삭제된 파일을 호출합니다. **수정:** 변수 기반 상대 경로도 대응표의 새 파일명으로 변환하세요.
- **MAJOR** — `utils_local/check/rename_shells_261120.py:237`: 동적 호출 패치가 빠져 `smoke.sh`의 `run_${t}.sh`와 확장자 없는 `exp_main/vjs_lora/...` 목록이 그대로 남습니다. 이동 후 smoke 검사가 실패합니다. **수정:** `split`·`ids`에 해당 목록과 동적 호출의 명시적 변환을 추가하세요.
- **MAJOR** — `utils_local/check/exp_keys_261120.py:18`: `ASSIGN`에 `re.MULTILINE`이 없어 앞에 실행문이 있는 B15·B16·B18·B19 등 진입 파일 8개가 변환에서 누락됩니다. **수정:** 줄 단위 탐색 또는 `re.MULTILINE`을 사용하세요.
- **MINOR** — `shells/offline/exp_main/lora_phys_gain/all_rows_wan.sh:24`: `pool_init`이 기본적으로 `${HOME}/tmp/gpu_pool.*`에 FIFO와 실행 상태 파일을 씁니다. **수정:** pool 임시 디렉터리를 `${ROOT}/workdir/_tmp/` 아래로 지정하세요.
- **MINOR** — `utils_local/check/check_layout.py:206`: 금지된 최상위 항목을 경고로만 출력해, 현재 구조에서도 `위반 0 건`과 종료 코드 0을 반환합니다. **수정:** 확정된 최상위 구조 위반을 `bad`에 포함하세요.
- **MINOR** — `research_log/shell_split_map_261120.tsv:107`: 해당 행과 128행은 본 표 밖의 `motion_loss_lora_improves_phys.sh`를 `spectral/ours`로 보내 사용자 확정 구조와 다릅니다. **수정:** 두 mode의 목적지를 `vjs/ours`로 변경하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 3 MINOR)