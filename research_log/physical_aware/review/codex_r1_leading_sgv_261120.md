- **MAJOR** — `utils_local/physical_aware/sgv_order.py:126`: `PC=NaN`, 비유한·빈 `sv`도 표 생성이 성공하며 잘못된 값을 저장합니다. **수정:** PC 범위·유한성과 `sv` 차원·길이·유한성을 검사하고, 실패 시 저장 전에 중단하세요.
- **MAJOR** — `shells/others/physical_aware/leading_sgv_body.sh:43`: score가 있고 `sv/*.npy`가 없으면 `measure.read_done()`이 해당 영상을 계속 건너뛰므로 같은 명령으로 재개해도 표 생성이 실패합니다. **수정:** 완료 조건에 유효한 `sv`를 포함하고 누락 항목만 재측정하세요.
- **MAJOR** — `utils_local/physical_aware/sgv_order.py:53`: IntPhys 2의 네 `type` 중 `1_Possible`·`2_Impossible`만 선택하여 pair 번호와 타당성이 완전히 결합됩니다. **수정:** 두 pair 번호를 모두 포함해 타당성별로 층화하거나 같은 scene·pair의 타당/위반 쌍을 추출하세요.
- **MINOR** — `utils_local/physical_aware/sgv_order.py:95`: NDCG가 동점을 입력 순서로 해소해 동일한 영상들의 행 순서만 바꿔도 `NDCG@1`이 1에서 0으로 달라집니다. **수정:** cutoff에 걸친 동점까지 포함해 동점 그룹의 기대 DCG를 계산하세요.
- **MINOR** — `shells/others/physical_aware/leading_sgv_body.sh:59`: 상수 PC 등으로 정의되지 않은 Kendall 값이 CSV에서 비어 있으면 `awk`가 요약에 `τ_b 0`으로 기록합니다. **수정:** 빈 값은 `NA` 또는 `정의 불가`로 출력하세요.
- **MINOR** — `utils_local/physical_aware/sgv_order.py:55`: 홀수 `LS_N`에서는 항상 한 영상이 부족해 실패합니다(`LS_N=9` → 8개 추출). **수정:** 두 그룹에 `n//2`, `n-n//2`개를 배분하고 양수 여부를 검증하세요.
- **MINOR** — `utils_local/physical_aware/sgv_order.py:120`: `ks=0`은 상수 0, 음수는 뒤쪽 원소를 제외한 합으로 조용히 계산되며 `ndcg_k`도 양수 검증이 없습니다. **수정:** 모든 k의 양수 여부와 singular value 개수에 대한 범위를 검증하세요.
- **MINOR** — `shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc.sh:14` 및 offline 동일 위치: `_exp.sh:11`의 here-string이 Bash 5.0에서 `DRY_RUN=1`에도 임시파일 쓰기를 시도하여 읽기 전용 환경에서 실패합니다. **수정:** 해당 입력을 임시파일 없는 process substitution으로 전달하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 5 MINOR)