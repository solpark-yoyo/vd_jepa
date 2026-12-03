- **MAJOR** — `shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_real_dpo_improves_phys.sh:21`: `GPU=0,0 --num_gpus 2`를 허용해 `gstage`가 같은 GPU lock을 두 번 획득하려다 대기할 수 있습니다. **수정:** GPU 번호의 중복을 검사하고 `exit 2`로 종료하세요.
- **MAJOR** — `shells/others/physical_aware/vjs_triplet_pref_body.sh:172`: 다중 GPU의 `base_row`는 `stage`를 직접 호출하고 `GPU_LOCK`도 비워 GPU별 lock 없이 실행됩니다. **수정:** `base_row`에도 `gstage`를 적용하세요.
- **MAJOR** — `utils_local/physical_aware/vjs_grpo.py:254`: rollout을 남은 항목 전체로 배치 처리하므로 GPU 수나 재개 시 남은 항목에 따라 bf16 계산과 영상·보상·gradient가 달라지고, 서로 다른 배치로 만든 캐시가 섞일 수 있습니다. **수정:** 각 rollout을 GPU 수와 재개 상태에 무관한 고정 배치로 생성하세요.
- **MAJOR** — `utils_local/physical_aware/vjs_grpo.py:290`: rank 0의 VJS 측정이 길어지면 다른 rank의 `broadcast`가 NCCL 기본 timeout에 걸려 학습이 실패할 수 있습니다. **수정:** 예상 측정 시간을 반영해 timeout 또는 장시간 대기 동기화 방식을 지정하세요.
- **MINOR** — `utils_local/common/multi_gpu.py:39`: `NUM_GPUS=abc`는 입력 오류인데 `exit 2`가 아닌 `exit 1`을 반환합니다. **수정:** 환경변수 정수 변환 실패를 잡아 `SystemExit(2)`로 처리하세요.
- **MINOR** — `shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_real_dpo_improves_phys.sh:19`: 명시적인 `--num_gpus=`가 빈 값 오류 대신 기본값 1로 바뀝니다. **수정:** 미설정일 때만 기본값을 적용하고 빈 값은 `exit 2`로 거부하세요.
- **MINOR** — `shells/others/physical_aware/vjs_triplet_pref_body.sh:204`: 평가 worker가 GPU 수 부족으로 `exit 2`를 반환해도 `die`가 기본 `exit 1`로 바꿉니다. **수정:** 해당 실패 경로들에서 `die`에 원래 종료 코드 `$?`를 전달하세요.
- **MINOR** — `utils_local/check/tests/physical_aware/test_vjs_triplet_ddp.py:104`: CPU gloo 시험이 실제 CUDA 장치 수 검사를 건너뛰지 않아 GPU 없는 환경에서는 launch 전에 실패합니다. **수정:** 시험 환경에 `MG_SKIP_CUDA_CHECK=1`을 설정하세요.
- **MINOR** — `shells/others/physical_aware/vjs_triplet_pref_body.sh:232`: `gpu_hours_stage`가 GPU 장수를 반영하지 않고, 다중 GPU lock 대기 시간도 포함할 수 있어 사용량이 부정확합니다. **수정:** lock 획득 후부터 단계별 실제 GPU 수를 곱해 기록하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 5 MINOR)