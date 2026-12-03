- `utils_local/physbench/evalcrafter_t6.py:169` — **MAJOR** — SD 이미지를 처음 생성한 arm은 resize 후 float 값을 쓰고 이후 arm은 양자화된 PNG를 읽어, arm 순서와 중단 시점에 따라 `SD_Score`가 달라짐; 생성 직후에도 저장된 이미지를 다시 읽거나 float 캐시를 사용할 것.
- `utils_local/physbench/evalcrafter_t6.py:229` — **MAJOR** — 재개 키가 DOVER 파일 크기, CLIP 경로, 영상 해시 등에만 의존하므로 모델이나 계산 코드가 바뀌어도 옛 점수와 새 점수를 혼합함; DOVER·CLIP·SDXL·Inception 가중치와 설정·코드 지문을 점수 및 이미지 캐시 키에 포함할 것.
- `utils_local/physbench/evalcrafter_t6.py:298` — **MAJOR** — `IS`와 `IS_std`의 유한성을 검사하지 않아 `--is_splits 1`, 프레임보다 많은 split 또는 0 확률에서 발생한 NaN을 결과 JSON에 저장할 수 있음; split 범위와 최종 점수를 검증하고 실패할 것.
- `utils_local/physbench/evalcrafter_t6.py:254` — **MAJOR** — VQA·SD·IS 모두 최대 8개 영상을 계산한 뒤 저장하므로 마지막 영상에서 중단되면 앞서 계산한 영상도 재개 시 반복됨; 영상별 계산 직후 결과를 저장할 것.
- `utils_local/physical_aware/pgml_repro.py:237` — **MAJOR** — Table 6 결합 시 영상 이름만 비교하므로 같은 이름으로 재생성된 영상의 EvalCrafter 점수와 이전 PhyGenBench 점수를 함께 표시할 수 있음; 두 평가의 영상별 SHA와 caption 지문을 대조할 것.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:83` — **MAJOR** — `GEN_BATCH` 변경은 생성 지문에서 거부되지 않아 재개 시 서로 다른 batch 크기로 생성한 영상이 섞일 수 있음; batch 크기를 생성 지문에 포함하고 불일치 시 중단할 것.
- `utils_local/physbench/evalcrafter_t6.py:225` — **MAJOR** — `--eval_dir`, `--record_dir`, `--sd_cache`를 임의 경로에 쓸 수 있으며 `pgml_repro.py:37`의 출력도 제한이 없음; 실제 출력 경로와 symlink를 검사해 결과를 `ROOT/workdir/` 안으로 제한할 것.
- `utils_local/physical_aware/pgml_repro.py:242` — **MINOR** — 일부 지표만 평가한 경우 미측정 지표를 `False`로 기록해 Full이 이기지 못한 것으로 판정함; 양쪽 값이 유한할 때만 비교하고 결측 판정은 `null`로 남길 것.
- `utils_local/physbench/evalcrafter_t6.py:229` — **MINOR** — `--metrics is` 또는 `sd`만 요청해도 사용하지 않는 `DOVER.pth`의 크기를 읽어 파일이 없으면 실행이 실패함; VQA를 요청한 경우에만 DOVER 지문을 만들 것.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:96` — **MINOR** — `DRY_RUN=1 EVALS=ec STAGES=table`에서도 `tee -a`가 로그를 생성하거나 수정함; dry-run에서는 표준 출력만 사용할 것.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:27` — **MINOR** — source하는 `_runtime_env.sh`가 일반 실행 시 HOME·캐시·임시 디렉터리를 `workdir/` 밖에 생성할 수 있음; 해당 경로를 `workdir/` 아래로 지정한 뒤 source할 것.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 4 MINOR)