- `utils_local/jepa_score/sv_trunc.py:91` — **MAJOR**: 오래된 shard 파일에 다른 영상의 행이 추가되면 파일 수정 시각이 바뀌어, 같은 ID의 오래된 점수와 프레임이 다른 파일의 최신 재측정 결과를 덮어쓴다. 수정: 행별 측정 순서나 시각으로 최신 행을 선택하고 `measure.last_lines`에도 같은 규칙을 적용한다.
- `workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:191` — **MINOR**: `read_vp_record`는 범위 밖 유한 점수도 채택하지만 VideoPhy 집계는 `[0, 1]`의 마지막 유효 점수를 사용하므로, 유효 행 뒤에 범위 밖 행이 있으면 정상 집계 결과를 거부한다. 수정: VideoPhy의 `read_scored(..., lo=0, hi=1)` 규칙을 재사용한다.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 1 MINOR)