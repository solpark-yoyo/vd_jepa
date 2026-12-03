공식 기본 생성 수치는 일치합니다. 구현 차이는 bf16 직접 로딩, alignment head 초기화, CPU offload, 배치 처리, 파일명 접미사와 원자 저장입니다. 최신 파일 기준으로 다음 문제가 남습니다.

- **MAJOR** — `shells/common/physical_aware/B15.sh:79`: VideoPhy-2는 전체 평가가 끝나야 저장하므로 중단하면 해당 SA/PC 단계의 완료 영상도 다시 평가합니다. **수정:** 공식 코드는 유지하고 wrapper에서 영상별 결과를 원자 저장·재개하도록 구현하세요.
- **MAJOR** — `shells/common/physical_aware/B15.sh:51`: shell PID에 보낸 `SIGTERM`이 GPU 자식 프로세스로 전달되지 않아 현재 단계가 끝날 때까지 계산이 계속됩니다. **수정:** 자식 process group에 신호를 전달하고 종료를 기다린 뒤 중단 상태를 기록하세요.
- **MAJOR** — `shells/offline/physical_aware/run_B15.sh:10`: offline 설정은 기본 `GPU_LOCK=''`이며, 13행은 `B15_OFFLOAD=none`이라 지정한 24 GB 공용 GPU 조건과 맞지 않습니다. **수정:** 공용 lock과 `model` offload를 기본으로 적용하세요.
- **MAJOR** — `utils_local/physbench/vrepa_gen.py:181`: `gen_conf.json`이 없어도 새 설정을 기록한 뒤 기존 MP4를 완료로 인정하여 출처 불명·손상 영상을 재사용합니다(`test_b15.py:68`도 1바이트 파일을 정상으로 취급). **수정:** 기존 영상의 설정 기록과 무결성을 검증하고 해당 테스트를 수정하세요.
- **MAJOR** — `utils_local/physbench/vrepa_gen.py:95`: checkpoint 지문이 경로와 크기만 사용하므로 같은 크기의 다른 가중치로 교체하면 재개 시 서로 다른 모델의 영상이 섞입니다. **수정:** 가중치 내용 hash 또는 검증된 불변 revision을 기록하세요.
- **MAJOR** — `utils_local/physbench/perprompt.py:66`: NaN을 거르지 않아 SA가 같고 PC가 NaN인 비교를 `max_abs_diff: 0.0`으로 기록합니다. **수정:** 읽을 때 모든 점수의 유한성·범위를 검사하고 잘못된 입력은 거부하세요.
- **MAJOR** — `shells/common/physical_aware/B15.sh:80`: 전달한 `B15_VP_BATCH`를 공식 VideoPhy-2 inference가 사용하지 않아 항상 영상 하나씩 처리합니다. **수정:** 공식 전처리·채점을 보존하는 runner에서 실제 배치 처리를 구현하세요.
- **MAJOR** — `shells/common/physical_aware/B15.sh:102`: 헤더의 “선행 없음”과 달리 `B8_ref` 점수를 필수로 요구하여, 없으면 생성·평가를 모두 마친 뒤 실패합니다. **수정:** B8 비교를 선택 사항으로 만들거나 시작 전에 필수 입력을 검사하세요.
- **MINOR** — `shells/online/physical_aware/run_B15.sh:18`: source하는 `_cfg.sh:16`이 `DRY_RUN=1`에서도 `mkdir`를 실행하여 외부 임시 디렉터리를 만들 수 있습니다. **수정:** 디렉터리 생성에도 `DRY_RUN` 조건을 적용하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:72`: Python bytecode와 임시 파일 경로를 제한하지 않아 공식 소스 아래 `__pycache__` 및 `~/tmp`에 기록합니다. **수정:** 두 Python 실행 환경에 `PYTHONDONTWRITEBYTECODE=1`과 `workdir/` 내부 `TMPDIR`를 설정하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:33`: 먼저 ROOT로 이동한 뒤 상대경로 `$0`을 재실행하므로 다른 폴더에서 시작한 `DETACH=1` 실행이 실패합니다. **수정:** `cd` 전에 진입 스크립트의 절대경로를 확보하세요.
- **MINOR** — `shells/common/physical_aware/B15.sh:50`: `PIPESTATUS[0]`만 반환하여 `set -o pipefail`이 있어도 `tee`의 기록 실패를 성공으로 처리합니다. **수정:** 전체 pipeline의 종료 상태를 반환하세요.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 4 MINOR)