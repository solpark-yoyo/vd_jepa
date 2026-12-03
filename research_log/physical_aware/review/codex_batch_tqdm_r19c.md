- **MAJOR** — `shells/online/exp_add/vjs_phy/leading_sgv_intphys2_pairs.sh:18` 및 `shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh:18`: 현재 적용된 몸통은 `LS_NUM_GPUS`를 GPU 단계에 전달하지 않아, 예를 들어 `GPU=2 NUM_GPUS=4`이면 한 장만 보이는 상태에서 네 장을 요청해 실패한다. **수정:** 실제 실행 몸통에 `--num_gpus "$LS_NUM_GPUS"`를 전달한다.
- **MAJOR** — `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:33`: `LS_GPU_LOCK_SHARED_OK=1`이면 `workdir/` 밖의 lock 파일을 생성·사용하며, 기존 4090 진입 shell은 이를 기본 활성화한다. **수정:** 서버의 관련 실행들이 공유하는 GPU lock을 `workdir/` 아래로 통일한다.
- **MINOR** — `utils_local/check/fake_gpu_worker.py:78`: 단일 GPU 재개 시 현재 목록에 없는 기존 결과를 삭제하므로 목록을 줄였다 복원하면 완료 항목을 다시 계산한다. **수정:** 현재 목록을 정렬한 뒤에도 목록 밖의 기존 유효 행을 보존한다.
- **MINOR** — `utils_local/check/fake_gpu_worker.py:65`: `--batch_size`가 0 이하이면 항목을 처리하지 않고 shard가 성공을 반환할 수 있다. **수정:** 인자를 1 이상의 정수로 검증한다.
- **MINOR** — `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:78`: GPU 행 번호를 기록한 뒤 단계 기록 전에 강제 종료되면, 재개 후 같은 번호의 CPU 단계가 GPU 시간으로 집계될 수 있다. **수정:** GPU 수와 단계 시간을 같은 레코드에 원자적으로 기록한다.
- **MINOR** — `utils_local/check/tests/physical_aware/test_leading_sgv_multi_gpu.py:65`: 현행 몸통이 구판이면 `--num_gpus` 전달 검사를 건너뛰어 스테이징 몸통을 적용 전에 검증하지 못한다. **수정:** 스테이징 몸통을 직접 실행하는 테스트를 추가하고 적용 대상의 전달 여부를 검증한다.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 4 MINOR)