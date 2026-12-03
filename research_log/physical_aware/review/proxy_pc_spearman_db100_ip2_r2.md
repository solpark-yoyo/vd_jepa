- `utils_local/physical_aware/proxy_pc_spearman.py:162` — **MAJOR**: IntPhys 2 순열은 Possible과 Impossible을 각각 같은 조건끼리만 바꾸므로, 표에 제시한 전체 영상 Spearman ρ의 일반적인 무상관 검정과 다릅니다. 예를 들어 두 값이 모두 조건별로만 구분되면 ρ=1이어도 p=1입니다. **수정:** 목표 귀무가설에 맞는 군집 검정을 사용하거나 조건부 통계량과 귀무가설을 명시하세요.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:172` — **MAJOR**: IntPhys 2의 clip 길이만 확인해 생성 후 바뀐 clip이나 다른 VJS 구간의 clip을 기존 VJS와 결합할 수 있습니다. **수정:** 원본 실행 lock 아래 각 clip의 `out_sha`, 원본 지문과 VJS 프레임 구간을 대조하고 불일치 시 중단하세요.
- `utils_local/physical_aware/proxy_pc_spearman.py:223` — **MAJOR**: `read_scores`가 여러 `scores*.jsonl`을 파일명 순으로 읽고 뒤의 비유한 기록을 무시해, 재측정 후 오래된 점수를 선택할 수 있습니다. **수정:** `measure_last_rows`로 충돌과 마지막 측정 상태를 확인하세요.
- `utils_local/physical_aware/proxy_pc_spearman.py:235` — **MAJOR**: score와 singular value의 전체 log 합만 비교하므로 합이 같은 다른 spectrum은 통과해 잘못된 Top-k 값을 낼 수 있습니다. **수정:** 측정 행과 `sv_matches_row`의 `sv_max`·`sv_min` 대조도 수행하고 불일치 시 중단하세요.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:15` — **MAJOR**: 공통 초기화에서 `HOME`이 비어 있거나 쓸 수 없으면 `/tmp/vd_jepa_home_<uid>`를 만들어 `workdir/` 밖에 씁니다. **수정:** 공통 초기화 전에 `HOME`을 `workdir/` 내부로 지정하고 검증하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 0 MINOR)