- **MAJOR** — `utils_local/physical_aware/b14_report.py:266`: 한 arm에 VideoPhy-2 파일이 없으면 전체 조건 검사를 생략하면서 나머지 arm의 점수는 출력해, 서로 다른 prompt·평가기 결과가 섞입니다. **수정:** VideoPhy-2가 있는 행끼리도 평가 조건을 검증하세요.
- **MAJOR** — `research_log/physical_aware/patches_261118/b17_probe.patch:30`: 재귀 검색으로 모은 서로 다른 학습 설정을 기존 `(loss, lr, lambda0, lambda_mode)` 키로 합쳐, 최신 80-step 모델이 유효한 40-step 모델을 밀어내고 필수 arm 오류를 발생시킵니다. **수정:** 대상 조건을 먼저 필터링하고 전체 학습 설정별로 최신 code 판을 선택하세요.
- **MAJOR** — `shells/others/physical_aware/B14.sh:43`: `src_sha`에 실제 학습 수식을 구현한 `backbone.py`가 없어, 해당 코드가 바뀌어도 이전 checkpoint를 재개하거나 완료된 LoRA를 재사용합니다. **수정:** `backbone.py`를 학습 코드 지문에 포함하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:144`: `table`은 점수의 유한성·범위를 검사하지 않아 `NaN`을 실패, `+inf`를 성공으로 집계합니다. **수정:** 임계값 비교 전에 모든 SA·PC 값의 유한성과 평가기별 범위를 검증하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:230`: 모든 행에서 같은 생성 설정 키가 누락되면 `None`끼리 같다고 판단하며, 빈 `gen_conf.json`도 통과합니다. **수정:** 비교 전에 생성기별 필수 키와 값의 존재를 검증하세요.
- **MAJOR** — `shells/others/physical_aware/B14.sh:119`: `DATA`가 `datasets/physical_aware/aux_latents/...`를 가리켜 학습 캐시와 `manifest.json`을 `workdir/` 밖에 생성·덮어씁니다. **수정:** `wd_data`로 출력 경로를 만들고 관련 소비자의 입력 경로도 맞추세요.
- **MINOR** — `shells/others/physical_aware/B14.sh:157`: 따옴표 없는 명령 치환으로 gate 인자를 전달해, ROOT 경로에 공백이 있으면 파일 경로가 분리되고 학습 후 판정이 실패합니다. **수정:** 인자를 배열에 담아 `"${args[@]}"`로 전달하세요.
- **MINOR** — `shells/others/physical_aware/B14.sh:90`: `PYE`·`PYC`에 bytecode 쓰기 억제가 없어 실행 시 `utils_local/**/__pycache__/`에 파일을 생성할 수 있습니다. **수정:** 두 실행 환경에 `PYTHONDONTWRITEBYTECODE=1`을 지정하세요.
- **MINOR** — `shells/others/physical_aware/B17.sh:41`: `gpu_yield`에 기록 경로를 지정하지 않아 기본값인 `$HOME/tmp/gpu_foreign_last_seen`과 `.log`에 씁니다. **수정:** 공유 상태·로그 경로를 `workdir/` 아래로 명시하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 3 MINOR)