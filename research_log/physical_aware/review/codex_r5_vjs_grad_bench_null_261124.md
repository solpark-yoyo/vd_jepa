- [utils_local/physical_aware/vjs_grad_bench.py:138](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/vjs_grad_bench.py:138) — **CRITICAL** — `P @ A @ P`의 구조적 영 고유값이 반올림으로 양수가 되어 `EPS`를 넘으면 역수가 기준 gradient를 오염시킬 수 있으며, 같은 문제가 `eig_terms_grad`에도 있습니다. **수정:** `n`의 직교 여공간에서 고유분해하고 영방향을 명시적으로 제외하세요.

- [utils_local/jepa_score/vjepa2_torch.py:361](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/vjepa2_torch.py:361) — **MAJOR** — `--ref_out foo --ref foo.npz`는 경로 충돌 검사를 통과하지만 NumPy가 `.npz`를 붙여 참조를 덮어쓴 뒤 자신과 비교하므로 검증이 거짓 성공합니다. **수정:** 실제 저장될 확장자를 반영해 두 경로의 충돌을 검사하세요.

- [shells/online/exp_add/vjs_phy/aprx_vjs_grad_matches_exact_grad.sh:29](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/aprx_vjs_grad_matches_exact_grad.sh:29) — **MAJOR** — 헤더에 비교 후보로 명시된 `hcg_m<m>`이 기본 `GB_METHODS`에 없어 기본 실행 결과에서 빠집니다. **수정:** 계획한 `hcg_m` 값을 기본 목록에 추가하거나 선택 실행 후보임을 헤더에 명시하세요.

VERDICT: REVISE (1 CRITICAL, 2 MAJOR, 0 MINOR)