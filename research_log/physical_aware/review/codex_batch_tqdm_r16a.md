- [sgv_order.py:259](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:259) — **MAJOR**: `clip`의 현재 원본 SHA를 VJS 측정 당시의 원본 지문과 대조하지 않아, 측정 후 원본이 바뀌어도 서로 다른 영상을 비교하며 `verified=true`가 될 수 있습니다. **수정:** VJS 측정 결과에 원본 지문을 연결하고 `src_sha`와 일치할 때만 검증을 통과시키세요.

- [sgv_order.py:402](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:402) — **MAJOR**: VideoPhy 입력 fingerprint와 클립은 대조하지만 `--videophy` CSV가 해당 fingerprint의 실행 결과인지는 확인하지 않아 다른 실험의 PC를 검증된 값으로 결합할 수 있습니다. **수정:** 점수 CSV의 해시나 실행 식별자를 fingerprint에 연결해 표 생성 시 검증하세요.

- [sgv_order.py:183](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:183) — **MAJOR**: `frames`를 최솟값과 최댓값으로 축약하고 원본 순서로 클립을 만들어 `reverse`, `shuffle`, `freeze`, `hflip`으로 측정한 VJS에도 서로 다른 입력을 검증된 것으로 비교할 수 있습니다. **수정:** score 행의 `transform`이 `none`인지 확인하거나 클립에 동일한 변환을 적용하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 0 MINOR)