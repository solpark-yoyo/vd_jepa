- `utils_local/physical_aware/vjs_latent_grad_bench.py:75` — **MAJOR**: 첫 VAE decode 이후 peak 통계를 초기화해 그 구간의 VRAM 최대치를 전체 peak에서 누락할 수 있습니다. 수정: 초기화 전에 해당 peak를 저장해 단계별 최댓값에 합치십시오.
- `utils_local/physical_aware/vjs_latent_grad_bench.py:211` — **MAJOR**: 기본값 `T=17, jepa_T=8, jepa_stride=2`에서 `frame_index`가 `[0,2,4,6,9,11,13,15]`를 반환해 지정된 stride 2와 다릅니다. 수정: 충분한 프레임이 있으면 중심 창에서 고정 stride로 인덱스를 선택하십시오.
- `utils_local/physical_aware/vjs_latent_grad_bench.py:130` — **MAJOR**: Wan 가중치를 파일 크기만으로 식별하므로 같은 크기의 다른 체크포인트로 재개하면 이전 결과와 섞일 수 있습니다. 수정: 가중치 내용 해시 또는 신뢰할 수 있는 불변 체크포인트 식별자를 기록하십시오.
- `utils_local/physical_aware/vjs_latent_grad_bench.py:182` — **MAJOR**: 재개 조건의 코드 지문에 `frame_index`, `clamp_frames`, `batched_jacobian` 등 실제 의존 코드가 빠져 변경 후에도 이전 행을 재사용합니다. 수정: 결과에 영향을 주는 의존 소스와 라이브러리 버전을 지문에 포함하십시오.
- `shells/others/physical_aware/vjs_latent_grad_bench_body.sh:8` — **MAJOR**: 상속된 `TODO_RUN_DIR`이 검증 없이 적용되어 Python의 경로 검사 전에 `workdir` 밖에 로그와 결과 디렉터리를 만들 수 있습니다. 수정: 공통 스크립트를 불러오기 전에 경로를 `workdir` 아래로 제한하십시오.
- `shells/online/exp_add/vjs_phy/aprx_vjs_latent_grad_matches_exact.sh:23` — **MAJOR**: `GPU_LOCK`에 `workdir` 밖 경로를 지정하면 그곳에 디렉터리와 lock 파일이 생성됩니다. 수정: lock의 실제 경로를 `workdir` 아래로 제한하십시오.
- `utils_local/physical_aware/vjs_latent_grad_bench.py:158` — **MAJOR**: `record_dir`만 검사하므로 그 아래의 기존 `ref`, `rows.jsonl`, `.lock` 심볼릭 링크를 통해 `workdir` 밖에 쓸 수 있습니다. 수정: 개별 출력 대상의 실제 경로를 검증하고 하위 심볼릭 링크를 거부하십시오.
- `shells/online/exp_add/vjs_phy/aprx_vjs_latent_grad_matches_exact.sh:8` — **MINOR**: 헤더는 모든 후보가 LayerNorm 영방향을 제거한다고 설명하지만 `rsvd_topk_grad`에는 해당 투영이 적용되지 않습니다. 수정: 헤더를 실제 계산에 맞추거나 `rsvd`에도 명시적으로 투영을 적용하십시오.
- `utils_local/physical_aware/vjs_latent_grad_bench.py:245` — **MINOR**: 서로 다른 요청 σ가 같은 scheduler 단계로 선택되면 동일한 표본이 평균에 중복 반영될 수 있습니다. 수정: 선택된 scheduler 단계의 중복을 검사하거나 제거하십시오.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)