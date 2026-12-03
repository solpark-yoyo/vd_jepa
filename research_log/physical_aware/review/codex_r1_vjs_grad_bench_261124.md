- [vjs_grad_bench.py:139](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:139) — **CRITICAL**: `preprocess`는 4차원 텐서를 반환하지만 모델은 5차원 입력을 요구해 기본 실행이 첫 영상에서 중단됩니다. 전처리 결과에 `unsqueeze(0)`을 추가하고 실제 실행 경로를 테스트하세요.

- [vjs_grad_bench.py:111](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:111) — **MAJOR**: 재개 조건에 영상 내용, 모델 가중치와 전처리 설정의 지문이 없어 같은 목록과 모델 폴더 이름으로 다른 입력의 결과를 섞을 수 있습니다. 이들의 지문을 기록하고 변경 시 재개를 거부하세요.

- [vjs_grad_bench.py:140](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:140) — **MAJOR**: reference 파일을 basename의 확장자 제외 이름으로 지정해 서로 다른 경로나 확장자의 영상이 충돌하면 잘못된 gradient와 비교할 수 있습니다. 전체 영상 ID의 해시를 파일 키로 사용하세요.

- [vjs_grad_bench.py:178](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:178) — **MAJOR**: 비유한 근사 gradient도 `ok=True`로 저장해 재개 시 건너뛰고 표에 NaN/Inf를 포함합니다. 점수와 gradient, 비교 지표의 유한성을 검사하고 실패로 기록하세요.

- [vjs_grad_bench.py:55](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:55) — **MAJOR**: 중단으로 개행 없이 잘린 JSONL 행을 무시한 뒤 그대로 append하면 다음 정상 행도 붙어서 유실됩니다. append 전에 불완전한 마지막 행을 제거하거나 복구하세요.

- [vjs_grad_bench.py:111](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:111) — **MAJOR**: `jac_chunk`, `ref_chunk`와 GPU가 재개 조건에 없어 시간과 VRAM 측정 조건이 다른 행을 섞을 수 있습니다. 측정에 영향을 주는 설정과 GPU 식별자를 조건에 포함하세요.

- [vjs_grad_bench.py:208](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:208) — **MAJOR**: 방법별 표본 집합이 달라도 각 행의 최대 VRAM을 비교하므로, 후보에 없는 영상의 exact 최대값을 기준으로 판정할 수 있습니다. 후보마다 동일한 영상 집합의 exact와 후보 측정값을 짝지어 집계하세요.

- [aprx_vjs_grad_matches_exact_grad.sh:22](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/aprx_vjs_grad_matches_exact_grad.sh:22) — **MAJOR**: 기본 표본은 한 prompt의 seed 영상만 포함하므로 평균을 일반적인 영상에 대한 근사 품질로 해석하기 어렵습니다. 여러 prompt와 장면을 사전 지정해 포함하거나 결론을 해당 prompt로 제한하세요.

- [vjs_grad_bench.py:239](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:239) — **MAJOR**: 음수 `p`를 허용해 실제로는 `k`보다 적은 특이값을 합산하면서 `rsvd_k<k>`로 기록할 수 있습니다. `p`, `q`, `eps_fd`와 `k+p`의 유효 범위를 실행 전에 검증하세요.

테스트는 실행하지 못했습니다. 사용 가능한 `python3`에 `pytest`가 설치되어 있지 않습니다.

VERDICT: REVISE (1 CRITICAL, 8 MAJOR, 0 MINOR)