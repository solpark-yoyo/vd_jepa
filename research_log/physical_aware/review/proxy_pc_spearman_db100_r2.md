- `shells/others/physical_aware/proxy_pc_spearman_body.sh:53` — **MAJOR**: 병렬 재실행 시 진행 중인 DB의 이전 JSON이 합쳐지고, 그 실행이 실패해도 결과가 `완료`로 남을 수 있습니다. 수정: 공통 lock 아래에서 해당 DB 결과를 무효화하고 진행·실패 중인 DB는 merge에서 제외합니다.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:118` — **MAJOR**: 공개 DB의 seed, OpenVid 모집단, IntPhys 2의 장면당 영상 수를 확인하지 않아 헤더와 다른 표본을 사용할 수 있으며, 같은 장면의 변형을 중복 사용하면 p값도 왜곡됩니다. 수정: 표본 추출 조건과 장면별 유일성을 검증합니다.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:118` — **MAJOR**: 공개 DB의 VJS 및 VideoPhy 모델 조건을 생성형 DB와 비교하지 않아 다른 모델로 측정한 값을 한 표에 합칠 수 있습니다. 수정: 모델과 가중치 지문을 비교하고 다르면 중단합니다.
- `utils_local/physical_aware/proxy_pc_spearman.py:142` — **MAJOR**: 동일한 영상 경로를 조용히 중복 제거하므로 100행 목록도 실제 표본 수가 100보다 작은 표로 나올 수 있습니다. 수정: 중복 경로를 오류로 처리하고 기대 표본 수를 검증합니다.
- `utils_local/physical_aware/proxy_pc_spearman.py:199` — **MAJOR**: 독립적인 `merge` 재실행에서 k 불일치 또는 모든 입력 누락으로 실패해도 이전 합친 표가 남습니다. 수정: 실패 시 기존 CSV·MD를 무효화하고 실패 재실행을 테스트합니다.
- `shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh:22` — **MINOR**: 호출하는 환경 초기화가 기본적으로 `workdir/` 밖의 `$HOME/.cache`와 `$HOME/tmp` 등을 생성할 수 있습니다. 수정: 캐시와 임시 경로 및 fallback을 `workdir/` 아래로 지정합니다.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)