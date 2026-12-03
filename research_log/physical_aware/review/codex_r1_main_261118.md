- **MAJOR** — `utils_local/physical_aware/b14_report.py:335`: PhyGenBench는 `Avg`만 읽어 평가 목록·생성 조건·평가기 차이를 검사하지 않고 `NaN`도 표에 출력합니다. **수정:** 목록과 지문을 대조하고 점수의 유한성·범위를 검증하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:303`: VideoPhy-2의 생성 설정을 읽지 않아 `nfe=20`과 `nfe=50`인 행도 같은 조건으로 통과합니다. **수정:** `vp2_setting`의 `gen_conf.json`도 행별로 비교하세요.
- **MAJOR** — `shells/others/physical_aware/_make_table.sh:24`: `SETTING=vp344_seed7_480x832x81`을 online에서 지정하면 추가 벤치마크는 `10개·seed42` 결과를 읽습니다. **수정:** prompt 묶음과 seed를 최종 `SETTING`에서 추출하세요.
- **MAJOR** — `shells/others/physical_aware/bench_all.sh:26`: `EVAL_SET`을 무시하여 online에서 `EVAL_SET=vp344`로 평가해도 `vp10`의 기존 method를 선택하거나 대상 없음으로 실패합니다. **수정:** method 실행·벤치마크·표가 동일한 평가 설정을 사용하게 하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:110`: 생성 prompt와 평가 caption을 그대로 비교하여 실제 VideoPhy-2 전체 목록의 2개 항목과 CogVideoX의 긴 prompt가 불일치로 처리되고 표 생성이 중단됩니다. **수정:** 영상 ID는 생성 목록과, 평가 caption은 평가용 `captions.csv`와 비교하세요.
- **MAJOR** — `shells/others/physical_aware/bench_all.sh:23`: LoRA rank를 16으로 고정하여 `RANK=32` 등으로 학습한 method의 추가 벤치마크 생성이 가중치 크기 불일치로 실패합니다. **수정:** 각 method의 학습 기록에서 rank와 필요한 alpha를 읽으세요.
- **MAJOR** — `utils_local/physical_aware/bench_plan.py:32`: 기존 prompt 불일치를 검사하기 전에 `eval_captions.csv`를 덮어써, 거부된 재실행도 기존 평가 입력을 변경합니다. **수정:** 두 CSV의 호환성을 모두 확인한 뒤에만 갱신하세요.
- **MAJOR** — `shells/others/physical_aware/physvid.sh:23`: `GEN_T=17`도 조용히 81프레임으로 실행하여 다른 method와 설정이 갈리고 최종 표에서 PhysVid가 누락될 수 있습니다. **수정:** 지원하지 않는 `GEN_T`를 실행 전에 오류로 거부하세요.
- **MINOR** — `utils_local/check/check_layout.py:16`: 절대경로 앞부분을 버리고 `..`도 검사하지 않아 외부 `/wrong/workdir/...`와 상위 폴더로 탈출하는 경로가 통과합니다. **수정:** 원래 경로의 `realpath`가 허용된 ROOT 하위인지 검증하세요.
- **MINOR** — `shells/others/check/check_layout.sh:17`: `pipefail`이 없고 process substitution의 실패도 회수하지 않아 `find` 실패나 대상 0개가 검사 성공으로 끝날 수 있습니다. **수정:** 검색 종료 상태를 명시적으로 확인하고 대상 0개를 실패 처리하세요.
- **MINOR** — `shells/others/check/check_layout.sh:18`: `TARGET_GLOB`을 Python에 전달하지 않아 다른 모델을 지정해도 shell 위치 검사는 기본 `_wan21.sh`만 대상으로 합니다. **수정:** 동일한 glob을 전달하고 Python에서도 `fnmatch`로 적용하세요.
- **MINOR** — `utils_local/physical_aware/physvid_gen.py:147`, `shells/others/physical_aware/bench_all.sh:35`, `shells/others/physical_aware/physvid.sh:34`, `shells/others/check/check_layout.sh:11`: 임시 작업공간·GPU lock·검사 로그를 기본적으로 `~/tmp` 또는 `/tmp`에 씁니다. **수정:** 해당 쓰기 경로를 `workdir/` 하위로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 4 MINOR)