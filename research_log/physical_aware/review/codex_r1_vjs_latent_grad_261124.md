- [utils_local/jepa_reward/jepa_grad.py:191](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/jepa_grad.py:191) — **CRITICAL**: 이전 latent의 causal cache를 `no_grad`로 만들어 이후 프레임을 통한 미분 경로가 끊기므로, 벤치의 `exact`도 실제 전체 `∂loss/∂x_t`의 정확값이 아닙니다. 수정: cache 경로를 포함한 전체 VAE VJP를 기준으로 계산하거나 판정 범위를 잘린 VJP로 명시하세요.

- [utils_local/jepa_reward/jepa_grad.py:142](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/jepa_grad.py:142) — **MAJOR**: 크기가 작은 `JTu(Y)`를 정규화 없이 fp32 유한차분에 사용해 섭동이 반올림으로 사라지면 `Q`와 gradient가 조용히 부정확해집니다. 수정: 방향을 정규화하고 결과에 원래 norm을 복원하거나 정확한 JVP를 사용하세요.

- [utils_local/physical_aware/vjs_latent_grad_bench.py:214](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_latent_grad_bench.py:214) — **MAJOR**: ① 단계 후 peak를 초기화해 전체 peak에서 해당 단계가 빠지며, `max_memory_allocated()`도 예약 메모리와 CUDA context를 제외하므로 헤더의 전체 VRAM 기준을 과소평가할 수 있습니다. 수정: 각 단계의 최고값을 보존하고 프로세스의 실제 GPU 사용량으로 전체 peak를 측정하세요.

- [utils_local/physical_aware/vjs_latent_grad_bench.py:127](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_latent_grad_bench.py:127) — **MAJOR**: Wan 지문에 실제 가중치와 일부 생성 설정이 빠져 같은 config의 다른 checkpoint로 재개하면 기존 기준값과 새 결과가 섞입니다. 수정: transformer·VAE·text encoder 가중치와 scheduler·tokenizer 설정을 조건 지문에 포함하세요.

- [utils_local/physical_aware/vjs_guidance_gen.py:288](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_guidance_gen.py:288) — **MAJOR**: 공유 `--videos_dir`에 출처를 확인할 수 없는 동명 MP4가 있어도 완료 항목으로 건너뛰어 다른 생성 조건의 영상을 현재 결과로 채택할 수 있습니다. 수정: 재사용할 각 영상에 대해 일치하는 생성 조건 기록을 확인하고 출처가 없으면 중단하세요.

- [utils_local/physical_aware/vjs_latent_grad_bench.py:110](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_latent_grad_bench.py:110) — **MAJOR**: 직접 실행 시 `--record_dir`과 `--out_dir`을 검증하지 않아 `workdir/` 밖에 결과를 쓸 수 있습니다. 수정: 두 출력 경로의 실제 경로와 내부 symlink를 검사해 `ROOT/workdir/` 내부로 제한하세요.

- [utils_local/physical_aware/vjs_guidance_gen.py:272](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_guidance_gen.py:272) — **MAJOR**: `--videos_dir`을 경계 검사 전에 생성하며 `--workdir_root`도 임의로 바꿀 수 있어 `workdir/` 밖에 쓸 수 있습니다. 수정: 고정된 `workdir/` 경계를 기준으로 실제 경로를 먼저 검사한 뒤 디렉터리를 생성하세요.

- [utils_local/physical_aware/vjs_guidance_gen.py:74](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_guidance_gen.py:74) — **MAJOR**: guidance 중 decoder 출력의 ±Inf가 내부 clamp로 유한값이 되면 선언된 비유한값 중단 조건을 통과할 수 있습니다. 수정: guidance decode에도 clamp 전 decoder 출력과 입력 latent의 유한성 검사를 적용하세요.

- [utils_local/physical_aware/vjs_latent_grad_bench.py:141](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_latent_grad_bench.py:141) — **MINOR**: 기본 정밀도의 `:g`로 만든 sigma key는 서로 다른 입력값끼리 충돌할 수 있어 기준 파일을 덮어쓰거나 재개 시 항목을 건너뜁니다. 수정: 충돌 없는 인덱스나 정밀 표현을 key에 쓰고 중복을 검증하세요.

- [utils_local/physical_aware/vjs_latent_grad_bench.py:218](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_latent_grad_bench.py:218) — **MINOR**: `time_stage2_s`에 ②뿐 아니라 ①과 offload 전후 시간도 포함됩니다. 수정: ② 시작과 종료 시각을 별도로 측정하세요.

- [shells/online/exp_add/vjs_phy/aprx_vjs_latent_grad_matches_exact.sh:19](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/aprx_vjs_latent_grad_matches_exact.sh:19) — **MINOR**: 여기서 불러오는 환경 설정이 일반 실행 시 홈 디렉터리나 `/tmp`에 캐시·임시 디렉터리를 만들 수 있습니다. 수정: 캐시와 임시 경로를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (1 CRITICAL, 7 MAJOR, 3 MINOR)