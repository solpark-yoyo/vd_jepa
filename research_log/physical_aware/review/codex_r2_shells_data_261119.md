- `shells/others/physical_aware/B9.sh:190` — **MAJOR**: `B9_RW_READY=1`이면 기존 `list.csv`의 그룹을 그대로 사용하여 `B9_RW_GROUP=caption`에서도 `all` 가중치로 학습할 수 있습니다. **수정:** 재사용 전 clip 목록·그룹·측정 조건을 현재 설정과 대조하십시오.
- `shells/online/physical_aware/run_B18.sh:88` — **MAJOR**: 대조군이 `clips=8, steps=40, seed=0`으로 고정되어 `B18_CLIPS`·`B18_STEPS` 등을 변경해도 서로 다른 학습 조건으로 승패를 판정합니다. **수정:** 대조군 설정을 연동하고 학습 입력·조건의 일치 여부를 검증하십시오.
- `shells/online/physical_aware/run_B17.sh:31` — **MAJOR**: 전달하는 `;` 구분 재귀 glob을 현재 `b17_probe.discover()`는 단일 디렉터리로 처리하여 B14 arm을 찾지 못하고 필수 arm 검사에서 실패합니다. **수정:** 소비 코드에 패턴 분리와 `recursive=True` 처리를 구현하십시오.
- `shells/_paths.sh:44` — **MAJOR**: `MODE=offline`을 무시하므로 offline 디렉터리에서 `bash run_B9.sh`로 실행하면 결과가 `workdir/online/`에 기록됩니다. **수정:** `MODE`를 경로 문자열 추정보다 우선하여 `WD_MODE`를 결정하십시오.
- `shells/others/physical_aware/B9.sh:142`, `shells/others/physical_aware/B14.sh:117` — **MAJOR**: offline `_cfg.sh`는 `MODE`만 설정하는데 GPU 대기 분기는 `FRONT_MODE`만 확인하여 offline 실행에도 online 대기를 적용합니다. **수정:** `${FRONT_MODE:-${MODE}}`로 실제 실행 모드를 판별하십시오.
- `shells/online/physical_aware/run_B18.sh:300` — **MAJOR**: `B18_EVAL_LIMIT`으로 일부 prompt만 생성해도 표에는 전체 `EP`를 전달하여 평가 개수·caption 검사에서 실패합니다. **수정:** 생성에 사용한 동일한 prompt 부분집합을 표에도 전달하십시오.
- `shells/online/physical_aware/run_B18.sh:169` — **MAJOR**: `B18_VP2=0`이어도 VideoPhy-2 가중치를 필수 검사하며, 최종 표도 VideoPhy-2 결과를 요구합니다. **수정:** 입력 검사와 표 생성까지 `B18_VP2`를 일관되게 적용하십시오.
- `shells/others/physical_aware/B9.sh:233` — **MINOR**: `--log_dir` 누락으로 `train_log.csv`와 `loss_curve.*`가 `ckpt/` 아래에 먼저 기록되며, 이후 복사해도 `workdir/` 밖의 결과가 남습니다. **수정:** `--log_dir "${TR}"`를 전달하고 plotting도 해당 로그를 읽도록 바꾸십시오.
- `shells/online/physical_aware/run_B18.sh:169` — **MINOR**: 조건부 경로를 따옴표 없는 명령 치환으로 추가하여 `DATA`·`RW_SRC`에 공백이 있으면 경로가 분리되고 입력 검사가 실패합니다. **수정:** 검사 대상을 배열로 만들고 조건부 경로도 따옴표로 감싸 추가하십시오.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)