- **CRITICAL — `utils_local/physical_aware/vjs_triplet_ddp.py:39`**: 존재하지 않는 `MG._preexec`를 참조해 `--num_gpus > 1`인 DPO·그룹 학습·online GRPO가 torchrun 시작 전에 실패합니다. **수정:** `MG._preexec_for(os.getpid())`를 사용하고 실제 launch 경로를 테스트하세요.

- **MAJOR — `utils_local/physical_aware/vjs_triplet_real.py:50`**: 중단된 다중 GPU 조각이 N=1 재인코딩 후에도 남아 본 파일보다 우선하므로, 입력이 A→B→A로 바뀌면 B의 latent를 A의 완료 결과로 잘못 인정할 수 있습니다. **수정:** N=1에서도 조각을 병합·제거하고 항목별 최신 지문을 보장하세요.

- **MAJOR — `utils_local/physical_aware/vjs_triplet_real.py:522`**: `groups --shuffle 1`의 RNG가 worker별로 같은 seed에서 시작해 shard 구성에 따라 그룹 라벨이 달라지고, 부모가 이미 완료된 그룹을 다시 씁니다. **수정:** N과 무관하게 그룹별 shuffle을 결정하고 완료된 파일은 재작성하지 않도록 하세요.

- **MAJOR — `utils_local/physical_aware/vjs_grpo.py:128`**: VJS subprocess가 `NUM_GPUS=N`과 전체 GPU 목록을 상속해 학습 모델이 올라간 모든 GPU에 V-JEPA worker를 추가로 띄우므로 메모리 부족으로 학습이 실패할 수 있습니다. **수정:** 평가에 사용할 GPU와 `NUM_GPUS`를 명시적으로 제한하거나 모델을 안전하게 내린 뒤 평가하세요.

- **MAJOR — `utils_local/physical_aware/vjs_triplet_ddp.py:74`**: DPO·그룹 학습에서 `--device cuda:0`을 지정하면 모든 rank가 GPU 0을 사용해 다중 GPU 실행이 실패할 수 있습니다. **수정:** 분산 실행에서는 CUDA device를 `local_rank`로 강제하거나 인덱스가 지정된 device를 거부하세요.

- **MAJOR — `shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_real_dpo_improves_phys.sh:25`**: GPU `0,1`의 단일 lock은 GPU `0` 단독 작업이나 `1,2` 작업의 lock과 달라 겹치는 GPU가 동시에 사용될 수 있습니다. **수정:** 사용하는 GPU별 공통 lock을 정렬된 순서로 모두 획득하세요.

- **MAJOR — `shells/others/physical_aware/vjs_triplet_pref_body.sh:98`**: LoRA, `resume.pt`, 학습 로그를 `ckpt/lora_ckpt/`에 써서 결과물의 `workdir/` 경계를 벗어납니다. **수정:** 학습 출력 경로를 `workdir/` 아래로 옮기세요.

- **MAJOR — `shells/others/physical_aware/vjs_triplet_real_body.sh:55`**: 추출한 영상과 index를 `datasets/ssv2/videos`에 써서 결과물의 `workdir/` 경계를 벗어납니다. **수정:** 추출 출력과 후속 입력 경로를 `workdir/` 아래로 옮기세요.

- **MINOR — `utils_local/physical_aware/vjs_grpo.py:294`**: 매 단계마다 rollout만 나눠 계약의 전체 `(단계, rollout)` 목록 `[r::N]` 배정과 달라지며, `group < N`이면 일부 rank가 학습에 참여하지 않습니다. **수정:** 전체 단위 목록을 평탄화한 뒤 rank별로 나누세요.

- **MINOR — `shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_real_dpo_improves_phys.sh:18`**: 마지막 인자가 값 없는 `--num_gpus`이면 오류 대신 기본값 1로 실행됩니다. **수정:** 값의 존재와 정수 형식을 먼저 검사하고 오류 시 exit 2 하세요.

- **MINOR — `shells/others/physical_aware/vjs_triplet_pref_body.sh:179`**: GPU 수 부족으로 학습기가 exit 2를 반환해도 `die`가 기본 exit 1로 바꿉니다. **수정:** stage의 반환 코드를 보존해 호출자에게 전파하세요.

VERDICT: REVISE (1 CRITICAL, 7 MAJOR, 3 MINOR)