- [vjs_grad_bench.py:116](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:116) — **CRITICAL**: 최종 `LayerNorm` 때문에 수학적으로 0이어야 하는 Jacobian 특이방향이 float32 오차로 `eps`를 넘어 기준 gradient에 포함됩니다. 기존 결과의 `sig_min`도 약 `7.9e-6` 이상이어서 모든 cosine 기준이 오염될 수 있습니다. **수정:** 알려진 영방향을 투영으로 제거하고 안정적인 정밀도로 기준값을 다시 계산하세요.

- [vjs_grad_bench.py:272](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:272) — **MAJOR**: 같은 record 디렉터리를 서로 다른 GPU에서 동시에 실행하면 설정 확인과 행 기록 사이에 잠금이 없어 중복 계산이나 다른 설정의 결과 혼합이 가능합니다. **수정:** `condition.json` 확인 전부터 결과 기록과 표 생성까지 record 단위 배타 잠금을 유지하세요.

- [aprx_vjs_grad_matches_exact_grad.sh:4](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/aprx_vjs_grad_matches_exact_grad.sh:4) — **MAJOR**: 실험 목적은 diffusion latent의 gradient 보존이지만 판정은 V-JEPA 입력 `x`의 cosine과 독립 실행 VRAM만 측정하므로 latent 방향 보존과 실제 파이프라인의 OOM 방지를 입증하지 못합니다. **수정:** latent까지 VJP한 방향과 전체 파이프라인 VRAM을 측정하거나 결론을 `x` 공간으로 제한하세요.

- [vjs_grad_bench.py:285](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:285) — **MINOR**: 성공한 `exact` 행은 있지만 해당 `ref_grad` 파일이 없으면 재개 시 `exact`를 건너뛰고 새 근사에서 반복적으로 중단합니다. **수정:** 완료 처리 전에 참조 파일을 검증하고 없거나 손상됐으면 `exact`를 다시 계산하세요.

- [vjepa2_score.py:101](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/vjepa2_score.py:101) — **MINOR**: `N < K`인 Jacobian에서 `gram`은 `direct`보다 0 특이값을 `K-N`개 더 반환해 점수가 달라집니다. **수정:** 내림차순 특이값을 `min(K, N)`개로 자르고 해당 직사각 행렬을 테스트하세요.

VERDICT: REVISE (1 CRITICAL, 2 MAJOR, 2 MINOR)