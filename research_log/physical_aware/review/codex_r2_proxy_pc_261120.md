- `utils_local/physical_aware/b21_corr.py:290` — **MAJOR** — VideoPhy의 공식 PC는 원점수 ≥ 0.5인 영상의 비율인데, 여기서는 연속 원점수를 그대로 평균·상관에 사용해 표의 PC가 공식 지표와 다릅니다. 공식 PC를 의도했다면 이진 판정으로 변환하고, 원점수를 의도했다면 지표 이름과 실험 정의에 명시하세요.
- `utils_local/physical_aware/b21_corr.py:302` — **MAJOR** — `--require_all 0`에서 WMReward 결측 영상을 분석 전에 제거해 JSON의 `n_missing`이 0으로 기록되고 두 proxy가 서로 다른 영상 집단을 비교할 수 있습니다. 원본 모집단 기준 결측을 기록하고 공통 유효 집단으로 비교하거나 결측 시 중단하세요.
- `shells/others/_runtime_env.sh:19` — **MINOR** — 일반 실행의 공통 초기화가 `${HOME}/.cache`와 `${HOME}/tmp`를 생성해 지정된 `workdir/` 밖에 씁니다. 캐시와 임시 디렉터리를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)