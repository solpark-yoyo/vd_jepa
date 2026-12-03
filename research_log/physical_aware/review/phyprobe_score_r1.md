- `utils_local/physical_aware/vjepa_proxy/plugins.py:373` — **MAJOR**: V-JEPA가 아닌 `phyprobe_official`도 기본 설정에서 WMReward를 이긴 V-JEPA proxy 후보로 판정됩니다. 수정: 비교 전용 evaluator를 후보 판정에서 제외하세요.
- `utils_local/physical_aware/vjepa_proxy/plugins.py:314` — **MAJOR**: pool 모델을 캐시에서 재사용하면 두 번째 평가 DB의 pool 중복 검사를 건너뛰어, 영상이 겹치는 경우 평가 데이터가 학습에 누출됩니다. 수정: 캐시 조회 전마다 중복을 검사하고 `_pool_ref`, `vljepa_text`에도 같은 검사를 적용하세요.
- `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py:50` — **MAJOR**: 이전 결과에 현재 목록에 없는 영상이 있으면 `shas[v]`에서 `KeyError`가 발생해 재개와 병합이 중단됩니다. 수정: 현재 목록에 있는 영상만 해시를 비교하세요.
- `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py:50` — **MAJOR**: clip 해시만으로 완료 여부를 판단해 모델 가중치, 전처리 또는 배치 설정이 바뀌어도 이전 점수를 재사용합니다. 수정: 모델과 계산 설정의 지문을 저장하고 재개 시 함께 비교하세요.
- `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py:69` — **MAJOR**: 재개 시 미완료 영상만 다시 묶어 `batch_size > 1`에서 배치 구성에 의존하는 bf16 점수가 달라질 수 있습니다. 수정: 원래 목록 기준 배치를 유지하고 미완료 배치를 통째로 재계산하거나 배치 크기를 1로 제한하세요.
- `shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh:51` — **MAJOR**: 입력 DB 식별 파일을 잠금 전에 확인·생성하므로 서로 다른 DB의 동시 실행이 같은 `VP_EXP`의 식별 정보를 잘못 남길 수 있습니다. 수정: `EXP` 잠금을 먼저 획득한 뒤 식별 파일을 확인·생성하세요.
- `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py:47` — **MINOR**: shard 탐색이 8개로 제한되어 `--num_gpus 9` 이상에서 결과를 재개하거나 병합하지 못합니다. 수정: 실제 shard 파일을 탐색하세요.
- `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py:68` — **MINOR**: 중단으로 마지막 JSON 줄이 잘린 상태에서 이어 쓰면 재계산한 첫 레코드도 손상되어 병합에 실패합니다. 수정: append 전에 불완전한 마지막 줄을 제거하세요.
- `shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh:23` — **MINOR**: 공통 초기화가 `HOME`을 사용할 수 없는 환경에서 `/tmp/vd_jepa_home_<uid>`를 만들어 `workdir/` 밖에 씁니다. 수정: 대체 `HOME`과 cache 경로를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 3 MINOR)