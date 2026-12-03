- `utils_local/check/split_vs_shells_261120.py:63` — **MAJOR**: offline `_all` 자식 프로세스의 학습 설정이 직접 실행하는 `vjs_draft`에 전달되지 않아, 다른 행과 학습 데이터·step·batch가 달라집니다. **수정:** 공통 학습 설정을 부모에서 준비하거나 모든 학습 행을 동일 runner로 실행하세요.
- `utils_local/check/rename_shells_261120.py:239` — **MAJOR**: `moved_to`가 남은 이동만 포함해, `main_rows_wan21.sh` 이동 후 중단·재실행하면 `main_table_rest_wan21.sh`가 삭제된 옛 경로를 참조합니다. **수정:** 상대 경로 변환에는 완료된 이동까지 포함한 전체 대응표를 사용하세요.
- `utils_local/check/split_vs_shells_261120.py:47` — **MAJOR**: `vs_wmreward_bon_wan22`가 필수 선행 작업인 `baseline` 생성을 실행하지 않아 기존 결과가 없는 환경에서는 WMReward 검증 단계가 실패합니다. **수정:** 실행 목록에 `baseline` 의존성을 추가하고 비교용 `ROWS`는 별도로 유지하세요.
- `utils_local/check/split_vs_shells_261120.py:66` — **MAJOR**: 직접 실행하는 `vjs_draft`는 `_front_wan.sh`에서 `B9_VP2=0`으로 실행되고 추가 벤치마크도 호출되지 않아, VideoPhy-2·PhyGenBench가 누락된 표를 만듭니다. **수정:** 해당 행 완료 후 `ONLY=vjs_draft`로 `extra_benches_wan22.sh`를 실행하세요.
- `utils_local/check/split_vs_shells_261120.py:31` — **MAJOR**: `videorepa_official`은 실제로 `videorepa_released`와 같은 결과를 쓰는 별칭인데 별도 행으로 추가되며, `SMOKE=1`이나 `EVAL_SET=vp10`에서는 비교 실행을 실패시킵니다. **수정:** `EXTRA_BASE`에서는 `videorepa_released`만 사용하고 공식 설정 검증은 별도로 실행하세요.
- `utils_local/check/split_vs_shells_261120.py:133` — **MINOR**: 생성 표시 `MARK`가 남아 있으면 수동 수정한 shell도 재생성 시 덮어써서 머리말의 수정 보호 약속을 지키지 못합니다. **수정:** 마지막 생성본의 해시와 비교해 수동 변경을 감지하고 건너뛰세요.
- `utils_local/check/check_layout.py:135` — **MINOR**: `SHELL_NEW`와 `SHELL_OK`가 옛 `vjs_lora/`·`lora_phys_gain/` 경로를 정상으로 인정해 이동 누락을 통과시킵니다. **수정:** 이번 대응표의 이전 경로를 명시적으로 위반 처리하세요.
- `utils_local/check/rename_shells_261120.py:245` — **MINOR**: `--diff_dir`가 ROOT 밖을 허용하고 300행에서 미리보기 파일을 기록하므로 결과의 `workdir/` 제한을 벗어납니다. **수정:** 미리보기 출력도 `workdir/_tmp/` 내부로 제한하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 3 MINOR)