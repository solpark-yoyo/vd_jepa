- `utils_local/jepa_reward/gen.py:257` — **MAJOR**: 다중 GPU 실행 중단 후 `N=1`로 재개하면 완료 항목은 건너뛰지만 기존 `gen_log.s*`는 병합하지 않아 항목 기록이 누락된다. 수정: 모든 N의 정상 종료 시 남은 shard 로그를 병합한다.
- `utils_local/jepa_reward/gen.py:146` — **MAJOR**: 병합 로그에 행을 추가한 뒤 shard 파일을 삭제하기 전에 중단되면 재개 시 같은 행이 중복된다. 수정: ID별로 중복 제거한 로그를 임시 파일에 작성하고 원자적으로 교체한다.
- `utils_local/jepa_reward/gen.py:286` — **MAJOR**: worker가 CSV 행을 쓰다 강제 종료되면 재개 시 불완전한 행 뒤에 새 행을 추가하고, 병합 시에도 이를 검증하지 않아 기록이 손상될 수 있다. 수정: 재개 전에 불완전한 마지막 행을 제거하고 완전한 행만 병합한다.
- `utils_local/jepa_reward/gen.py:189` — **MAJOR**: GPU 수 검증이 `N>1`에서만 실행되어 `--num_gpus 0`이나 음수도 진행하고, `N=1`에서 가시 GPU가 없어도 요구된 exit 2를 반환하지 않는다. 수정: 모든 N에 대해 작업 시작 전에 범위와 가용 GPU 수를 검증한다.
- `utils_local/common/multi_gpu.py:42` — **MAJOR**: `CUDA_VISIBLE_DEVICES`의 토큰 수를 실제 가시 GPU 수로 간주하므로 `0,9,1`처럼 유효하지 않은 장치가 포함되면 GPU 부족을 놓치고 파일 작성 후 worker가 실패할 수 있다. 수정: CUDA가 실제 인식한 장치 수와 선택 목록을 검증하고 부족하면 쓰기 전에 exit 2로 종료한다.
- `utils_local/common/multi_gpu.py:82` — **MAJOR**: 부모가 자식의 `PR_SET_PDEATHSIG` 설정 전에 종료되면 자식이 계속 실행되어 재개한 worker와 산출물 쓰기가 충돌할 수 있다. 수정: 부모 PID를 전달하고 신호 설정 후에도 부모가 같은지 확인해 달라졌으면 즉시 종료한다.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 0 MINOR)