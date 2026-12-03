- `utils_local/physical_aware/b21_corr.py:305` — **MAJOR** — `--require_all 0`에서 원래 상위 영상이 결측이면 남은 `top` 수로 `k`를 다시 세어 두 proxy의 상·하위 선별 수가 줄거나 0이 된다. 수정: 원본 `ranks`의 prompt별 `k`를 보존하고 유효 영상이 `2k`보다 적으면 명시적으로 처리한다.
- `shells/others/_runtime_env.sh:19`, `shells/online/physical_aware/_cfg.sh:23` — **MINOR** — 일반 실행에서 캐시·임시 디렉터리와 online GPU lock을 기본적으로 `workdir/` 밖의 `${HOME}` 아래에 만든다. 수정: 캐시·임시 경로와 공용 lock을 `workdir/` 아래로 통일한다.
- `shells/others/physical_aware/gen_rank_corr_body.sh:62` — **MINOR** — `B21_VP_BATCH`를 VideoPhy-2에 전달하지만 해당 inference는 영상을 하나씩 처리하므로 설정한 배치 크기가 적용되지 않는다. 수정: 실제 배치 추론을 구현하거나 VideoPhy-2의 배치 크기가 1임을 설정과 실행 안내에 명시한다.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 2 MINOR)