- **MAJOR** — `utils_local/jepa_reward/aux_data.py:104`: `wan`은 파일 크기만으로 모델을 식별해, 같은 크기의 다른 가중치로 바꿔도 이전 latent·embedding을 재사용합니다. **수정:** 모든 backbone에서 가중치 내용 지문을 비교하세요.
- **MAJOR** — `utils_local/jepa_reward/aux_data.py:117`: `wan` manifest가 `--root`와 CSV 절대 경로를 보존하지 않아 REPA가 전처리 때와 다른 영상을 읽거나 경로 오류로 중단됩니다. **수정:** 절대 `root`·`clips`를 저장하고 재사용 조건에도 포함하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:303`: 별도 `vp2_setting`의 생성 조건은 검사하지 않아 VideoPhy-2의 `nfe=2`와 `nfe=50` 결과도 같은 조건으로 통과합니다. **수정:** 해당 setting의 `gen_conf.json`도 행별로 비교하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:336`: PhyGenBench의 `Avg`를 생성 조건·평가기·평가 목록·완료 여부 검증 없이 표에 넣습니다. **수정:** fingerprint와 전체 평가 목록, 점수 유한성을 확인한 뒤 집계하세요.
- **MAJOR** — `utils_local/physical_aware/bench_plan.py:32`: 기존 prompt와 불일치해 실패하는 실행도 먼저 `eval_captions.csv`를 덮어써 기존 평가 입력을 훼손합니다. **수정:** 두 CSV의 일치 검사를 모두 통과한 뒤 파일을 교체하세요.
- **MAJOR** — `utils_local/physical_aware/physvid_gen.py:234`: 서로 다른 ID가 같은 caption을 가지면 `by_caption`이 마지막 항목만 남겨 다른 ID의 물리 설명으로 생성합니다. **수정:** 현재 batch의 prompt ID로 `pos`·`neg`를 조회하세요.
- **MAJOR** — `utils_local/jepa_reward/aux_data.py:147`: NaN/Inf latent·embedding도 완료 파일로 저장하며, 재실행 시 `done()`이 이를 건너뜁니다. **수정:** 저장 전과 재사용 판정에서 `torch.isfinite()`를 검사하세요.
- **MAJOR** — `utils_local/physical_aware/b18_train.py:139`: `--expect_n 0`이면 CSV를 현재 manifest 길이로 잘라, 일부 clip이 빠진 manifest도 검사를 통과합니다. **수정:** 0일 때 CSV 전체와 비교하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:110`: 평가 caption보다 `gen/list.csv`의 생성 prompt를 우선해, 긴 prompt로 생성하고 공식 caption으로 평가한 정상 VideoPhy-2 결과를 거부합니다. **수정:** caption은 `record/captions.csv`와, 생성 완료 여부는 video ID 목록과 대조하세요.
- **MINOR** — `utils_local/physical_aware/physvid_gen.py:147`: 임시 디렉터리·링크를 `workdir/` 밖의 `TMPDIR` 또는 `/tmp`에 만들고 중단 시 남깁니다. **수정:** `workdir/` 아래에 생성하고 `finally`에서 cwd 복원과 정리를 수행하세요.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 1 MINOR)