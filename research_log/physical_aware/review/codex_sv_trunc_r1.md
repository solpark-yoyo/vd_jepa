- `utils_local/jepa_score/measure.py:350` — **MAJOR**: 유한한 score만으로 완료를 판단해 `--save_sv 0`으로 측정했거나 파일이 삭제된 영상을 `--save_sv 1` 재개 시에도 건너뛴다. 수정: 요청된 `sv`·`emb` 파일의 존재와 유효성도 완료 조건에 포함한다.
- `utils_local/jepa_score/measure.py:324` — **MAJOR**: 서로 다른 샤드 수나 목록으로 같은 출력 폴더를 동시에 실행하면 락이 달라 동일 영상을 중복 측정하고 `sv`·`emb`를 덮어쓸 수 있다. 수정: 출력 폴더의 샤드 구성과 목록을 고정해 검증하거나 영상별 락을 사용한다.
- `utils_local/physical_aware/sgv_order.py:295` — **MAJOR**: VideoPhy CSV에서 서로 다른 경로의 동일 basename을 마지막 PC 값으로 덮어써 잘못된 영상과 결합할 수 있다. 수정: CSV의 basename 충돌을 거부하거나 전체 영상 ID로 결합한다.
- `utils_local/physical_aware/truncated_vjs.py:456` — **MAJOR**: scene 없는 영상의 가상 cluster 이름 `v{i}`가 실제 scene ID와 같으면 독립 영상이 같은 cluster로 묶여 bootstrap과 AUROC 분산이 틀어진다. 수정: 실제 scene과 충돌하지 않는 별도 식별자를 사용한다.
- `utils_local/physical_aware/truncated_vjs.py:596` — **MAJOR**: 입력 영상의 stem이 중복되어 종료할 때 이전 결과를 남겨 이후 `table`이 오래된 결과를 읽을 수 있다. 수정: 오류 종료 전에 `_invalidate(_outs(a.out_dir))`를 호출한다.
- `utils_local/jepa_score/measure.py:139` — **MINOR**: `source.json`에 현재 작업 디렉터리 기준 상대 경로를 저장하고 문자열로 비교해, 동일한 입력을 다른 디렉터리에서 절대 경로로 지정하면 재개를 거부한다. 수정: 경로를 고정된 ROOT 기준으로 정규화하고 실제 경로를 비교한다.
- `utils_local/jepa_score/measure.py:347` — **MINOR**: `--limit -1`을 허용해 마지막 영상을 조용히 제외하고 완료로 표시한다. 수정: 인자 검증에서 `--limit >= 0`을 강제한다.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 2 MINOR)