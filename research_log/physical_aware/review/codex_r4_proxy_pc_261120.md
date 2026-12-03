- [utils_local/physical_aware/b21_corr.py:71](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b21_corr.py:71) — **MINOR** — `vjs`의 `±inf`를 그대로 순위와 상관 계산에 넣을 수 있으므로 `math.isfinite`로 검사하고 비유한 값이면 중단하세요. 정상 B20 생성 경로에서는 유한값을 검사합니다.
- [shells/others/_runtime_env.sh:19](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/_runtime_env.sh:19) — **MINOR** — 일반 실행에서 `~/.cache`와 `~/tmp` 등을 ROOT 밖에 만들 수 있으므로 캐시와 임시 디렉터리를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 0 MAJOR, 2 MINOR)