- **MAJOR** — `shells/others/check/run_B16_memtest.sh:76`: `train_log.csv`의 CRLF에서 `\r`이 `PEAK`에 남아 정상 학습도 숫자 검사에 실패합니다. **수정:** `csv.DictReader`로 `peak_vram_mib`를 숫자로 읽어 최댓값을 계산하세요.
- **MAJOR** — `shells/others/check/run_B16_smoke.sh:48`: 99행에서 읽은 peak의 `\r`을 JSON 문자열에 그대로 넣어 완료 결과가 잘못된 JSON이 됩니다. 기존 학습 로그로 재현했습니다. **수정:** `printf` 대신 `json.dump`로 결과를 직렬화하세요.
- **MAJOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:17`: adhoc 네 파일 모두 `DRY_RUN=1`에서도 생성·평가와 파일 쓰기를 실행합니다. **수정:** `b3_metrics.sh`, `b3_pgml.sh`, `b9_eval_first.sh`를 포함해 모든 실행·쓰기 작업을 `run_cmd` 또는 DRY_RUN 조건으로 감싸세요.
- **MAJOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:19`, `shells/online/physical_aware/adhoc/b3_metrics.sh:11`: caption 생성·교체 실패와 영상 복사 실패를 무시하여 이전 파일로 평가하고 `ALLDONE`을 출력할 수 있습니다. **수정:** 각 변환·`mv`·`cp` 실패 시 즉시 비정상 종료하세요.
- **MAJOR** — `shells/others/check/preflight_official.sh:77`: PhyGenBench 모델은 가중치 파일 하나만 있으면 통과하므로 LLaVA 등의 shard가 빠져도 준비 완료로 판정합니다. **수정:** 실제 사용할 snapshot의 index에 있는 모든 shard와 필수 설정 파일을 검사하세요.
- **MAJOR** — `shells/others/check/preflight_official.sh:81`: 기본 Wan 실행의 PGML 평가에 필요한 `pgml/clip-vit-base-patch32`를 검사하지 않습니다. 이 모델이 없으면 `b5_metrics`는 CLIP 지표를 생략하고 성공 종료합니다. **수정:** 해당 모델의 config·tokenizer·가중치 검사를 추가하세요.
- **MINOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:17`: adhoc 네 파일의 `PYTHONPATH=$ROOT`, `$PY`, `$L` 등이 인용되지 않아 공백이 있는 경로로 옮기면 인자가 분리됩니다. **수정:** 모든 경로 확장을 인용하고 선택적 인자는 배열로 전달하세요.
- **MINOR** — `shells/README.md:56`: `shells/check/`에 같은 이름의 전달 stub이 있다는 설명과 달리 이동한 세 점검 shell의 stub은 없습니다. **수정:** 해당 파일들은 `shells/others/check/`에서만 실행한다고 명시하세요.
- **MINOR** — `CLAUDE.md:16`, `shells/_paths.sh:33`: 문서의 평가 경로는 `<prompt_name>`이지만 구현은 `<bench>`를 사용하며, `_paths.sh`의 표·실행·캐시 경로 설명에는 `<online|offline>/<exp_main|exp_smoke>`가 빠져 있습니다. **수정:** 설명을 `wd_eval`과 `_wd_base`의 실제 반환 경로에 맞추세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 3 MINOR)