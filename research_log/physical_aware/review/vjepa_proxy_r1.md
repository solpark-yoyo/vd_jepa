- `utils_local/physical_aware/vjepa_proxy/table.py:155` — **MAJOR**: 같은 데이터에서 여러 proxy를 고르고 각 proxy의 ρ가 0과 다른지만 검정해 WMReward 대비 우월성을 판정합니다. 수정: 별도 holdout에서 사전 지정한 proxy의 대응 상관계수 차이를 검정하고 다중비교를 보정하세요.
- `utils_local/physical_aware/vjepa_proxy/plugins.py:137` — **MAJOR**: `ctx_gain_s2`는 c4의 뒤 12프레임 오차와 c12의 마지막 4프레임 오차를 비교해 예측 구간 차이를 context 효과로 혼동합니다. 수정: 두 설정의 동일한 마지막 4프레임 token 오차를 비교하세요.
- `shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh:37` — **MAJOR**: 상대 경로 `VP_EXP`를 현재 디렉터리에서 검사한 뒤 ROOT로 이동해 사용하므로 실제 결과가 검사한 `workdir/` 밖에 쓰일 수 있습니다. 상대 `VP_DB100`도 다른 곳을 읽을 수 있습니다. 수정: 검사 전에 두 경로를 절대 경로로 정규화하고 그 값을 사용하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:181` — **MAJOR**: 재개 조건이 checkpoint 크기와 clip 디렉터리 경로만 확인해 같은 크기의 가중치나 같은 경로의 영상이 교체되면 오래된 결과를 재사용합니다. 수정: checkpoint와 각 clip의 내용 지문을 캐시 조건에 포함하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:172` — **MAJOR**: 유한성 검사 전에 모든 NaN을 제거하므로 예상치 못한 NaN도 저장되고 완료된 추출로 간주됩니다. 수정: `rand`의 의도된 미마스킹 위치만 NaN을 허용하고 나머지는 거부하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:163` — **MAJOR**: `VP_DBS`로 한 DB만 평가해도 결과에 “두 DB 모두”라고 판정합니다. 수정: 두 DB가 모두 평가된 경우에만 해당 문구를 출력하세요.
- `shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh:34` — **MINOR**: `wc -l`은 CSV의 quoted 필드 안 줄바꿈도 영상으로 세어 영상 수와 결과 폴더 이름을 잘못 정할 수 있습니다. 수정: CSV 파서로 레코드 수를 세세요.
- `shells/others/_runtime_env.sh:19` — **MINOR**: 공통 환경 설정이 일반 실행에서 HOME·캐시·임시 디렉터리를 `workdir/` 밖에 생성할 수 있습니다. 수정: 공통 스크립트를 불러오기 전에 해당 경로를 `workdir/` 아래로 지정하세요.
- `utils_local/physical_aware/vjepa_proxy/grid.py:160` — **MINOR**: 재개 검사에 clip·caption 변경과 JPEG 존재 여부가 빠져 오래된 영상이나 누락된 JPEG를 건너뜁니다. 수정: 입력 지문과 모든 출력 파일의 존재를 확인하세요.
- `utils_local/physical_aware/vjepa_proxy/grid.py:112` — **MINOR**: `VP_FRAC`을 변경해도 영상에는 항상 상하위 5%라고 표시합니다. 수정: 실제 선택 비율을 레이블에 반영하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 4 MINOR)