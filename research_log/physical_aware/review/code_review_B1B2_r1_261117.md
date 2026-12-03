- **MAJOR** — `shells/common/physical_aware/B1.sh:103`: 각 집합에서 하나씩만 유한한 score가 있어도 `예`로 판정하여 “video별 score 산출” 기준을 충족하지 못합니다. **수정:** 두 집합이 비어 있지 않고 목록의 모든 video에 유한한 score가 있을 때만 통과시키세요.
- **MAJOR** — `shells/common/physical_aware/B2.sh:17`: 캐시 검사가 목록·coverage·`SPLIT/T/FPS`를 확인하지 않아 다른 실험의 판정을 재사용하며, 선택한 score 파일이 없어도 성공 종료합니다. **수정:** 입력 존재·완료 검증 후 모든 입력과 설정의 fingerprint가 일치할 때만 생략하세요.
- **MAJOR** — `shells/common/physical_aware/B2.sh:63`: 중복 ID의 첫 기록을 보존하므로 `score: null` 뒤에 재시도로 얻은 정상 score가 있어도 버려져 complete quartet이 사라집니다. **수정:** ID별 마지막 유한한 score를 우선하여 병합하세요.
- **MAJOR** — `shells/common/physical_aware/B2.sh:37`: `score: null`도 측정 완료로 세어, 유한한 score가 4/8개뿐인 입력도 완료 검사를 통과합니다. **수정:** 유한한 score가 있는 ID만 `seen`에 포함하고 목록 전체의 성공을 확인하세요.
- **MAJOR** — `utils_local/physical_aware/b1_coverage.py:49`: 재개 키가 `(scene, pair)`뿐이어서 입력 video·`T/fps/window/thr` 변경을 무시하고, 75행의 요약에는 현재 목록에서 제외한 짝까지 포함합니다. **수정:** 입력·설정 fingerprint를 검증하고 현재 목록에 해당하는 유효 행만 재사용·집계하세요.
- **MAJOR** — `utils_local/physical_aware/b1_coverage.py:49`: 중단으로 잘린 마지막 행도 완료 처리합니다. 실제로 `s,1`만 남은 행을 건너뛰고 정상 짝처럼 집계했습니다. **수정:** 전체 필드와 값을 검증하고 불완전한 마지막 행을 제거한 뒤 해당 짝을 재계산하세요.
- **MAJOR** — `utils_local/physical_aware/b2_pairs.py:98`: 같은 scene의 두 pair를 독립 표본으로 검정하여 scene 내부 상관이 있으면 보조 p값이 과소평가됩니다. **수정:** scene별 차이를 집계하거나 scene 단위로 부호를 함께 뒤집는 검정을 사용하세요.
- **MINOR** — `shells/common/physical_aware/B2.sh:20`: 첫 실행에서 `판단 불가`로 exit 6을 반환해도 재실행하면 캐시 분기에서 exit 0으로 바뀝니다. **수정:** 캐시된 판정이 `판단 불가`이면 exit 6을 유지하세요.
- **MINOR** — `shells/common/physical_aware/B1.sh:11`, `shells/common/physical_aware/B2.sh:9`: `_todo.sh`가 ROOT로 이동한 뒤 상대 경로로 `_paths.sh`를 읽어, `shells/`에서 실행하면 source가 실패하고 `/B1_list_Main.csv` 같은 잘못된 경로가 조립됩니다. **수정:** `${COMMON_DIR}/_paths.sh`를 사용하고 source 실패 시 종료하세요.
- **MINOR** — `shells/online/physical_aware/run_B1.sh:15`, `shells/online/physical_aware/run_B2.sh:15`: 호출하는 `_cfg.sh:16`이 `DRY_RUN=1`에서도 `mkdir`을 실행하며, fallback은 `workdir/` 밖의 `${HOME}/tmp`입니다. **수정:** 디렉터리 생성을 DRY_RUN 검사로 보호하고 임시 경로를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 3 MINOR)