- `shells/others/physical_aware/proxy_pc_spearman_body.sh:119` — **MAJOR** — `PS_RUN_LS=0`에서는 공개 DB의 clip 내용과 기존 VideoPhy 점수의 지문을 대조하지 않아 변경된 영상의 WMReward와 이전 PC를 결합할 수 있다. **수정:** clip과 PC 기록의 지문을 대조하고 불일치하면 중단한다.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:47` — **MAJOR** — 공통 조건에 체크포인트 경로만 기록하므로 DB별 실행 사이 같은 경로의 모델이 교체되면 서로 다른 모델의 결과를 합칠 수 있다. **수정:** 모델 지문을 공통 조건과 공개 DB 결과에 기록하고 병합 전에 비교한다.
- `shells/others/physical_aware/proxy_pc_spearman_body.sh:87` — **MAJOR** — `PS_DBS`로 공개 DB 하나만 선택해도 선행 스크립트는 기본적으로 두 DB를 모두 실행하며, `PS_N`, `PS_T`, `PS_FPS`도 전달받지 못한다. **수정:** 공개 DB별 선행 실행의 lock·조건을 분리하고 선택된 DB와 설정을 전달한다.
- `shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh:26` — **MINOR** — 쓰기 불가능한 기존 디렉터리를 `PS_TMPDIR`로 지정하면 `_cfg.sh`가 `${HOME}/tmp`로 대체해 `workdir/` 밖에 쓸 수 있다. **수정:** 쓰기 가능 여부를 검사해 실패 처리하거나 `workdir/` 안으로 대체한다.
- `shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh:9` — **MINOR** — 헤더는 p < 0.05만 표시 조건으로 적지만 실제로는 `n >= 20`도 요구한다. **수정:** 헤더에 표본 수 제한과 설정 가능한 `PS_ALPHA`를 명시한다.
- `utils_local/physical_aware/proxy_pc_spearman.py:214` — **MINOR** — JSON의 `test`는 scipy 검정이라고 표시하지만 `spearman_p`에는 순열 검정 p값이 저장된다. **수정:** `test`를 순열 검정으로 기록하고 t 근사값은 `spearman_p_t`로 구분한다.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 3 MINOR)