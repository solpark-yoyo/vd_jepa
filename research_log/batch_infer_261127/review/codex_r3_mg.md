- **MAJOR — `utils_local/common/shard.py:118`**: `merge_jsonl`이 NaN이나 입력 불일치로 완료 판정에서 제외한 기존 행도 최종 파일에 남겨, 재계산된 행과 중복되고 결과를 오염시킵니다. 수정: 유효한 현재 항목만 ID별 하나씩 선택해 기록하세요.
- **MAJOR — `utils_local/common/multi_gpu.py:42`**: `CUDA_VISIBLE_DEVICES`의 문자열 개수만 세므로 존재하지 않거나 중복된 장치를 포함해도 GPU가 충분하다고 판단합니다. 수정: 실제 CUDA가 인식한 장치 수와 순서를 확인하고 부족하면 exit 2로 종료하세요.
- **MAJOR — `utils_local/common/multi_gpu.py:34`**: `--num_gpus 0`이나 음수는 단일 GPU 경로로 실행되며, GPU가 없을 때 `--num_gpus 1`도 부족 검사를 거치지 않습니다. 수정: 모든 N에 대해 인자 파싱 직후 값과 가용 장치 수를 검증하세요.
- **MAJOR — `utils_local/common/multi_gpu.py:114`**: `Popen()` 도중 중단 신호가 오면 아직 `procs`에 등록되지 않은 worker를 종료하지 못해 장시간 계속 실행할 수 있습니다. 수정: 생성 직후 중단 여부를 다시 확인하고 해당 process group을 종료하세요.
- **MAJOR — `utils_local/common/multi_gpu.py:82`**: 부모가 `prctl(PR_SET_PDEATHSIG)` 등록 전에 SIGKILL되면 worker가 고아로 남아 재개 실행과 충돌할 수 있습니다. 수정: 원래 부모 PID를 전달하고 등록 직후 부모가 바뀌었는지 검사해 종료하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 0 MINOR)