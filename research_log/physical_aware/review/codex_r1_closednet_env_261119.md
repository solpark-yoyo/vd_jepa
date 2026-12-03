- **MAJOR** — `shells/others/physical_aware/bench_all.sh:55`: `wmreward`·`vjs_guidance`도 일반 생성기로 실행되어 다른 방법의 점수가 해당 method 이름으로 저장됩니다. 수정: method별 전용 생성기로 분기하거나 지원하지 않는 method를 거부하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:318`: VideoPhy용 344개 영상을 그대로 VideoPhy-2에 평가하므로 공식 VideoPhy-2 결과와 비교할 수 없습니다. 수정: VideoPhy-2 공식 590개 prompt로 별도 생성·평가하세요.
- **MAJOR** — `shells/others/physical_aware/cog_method.sh:84`: 같은 개수의 다른 `CLIPS_CSV`로 실행하면 기존 학습 기록을 덮어써, 이후 벤치마크가 이전 VideoPhy 점수와 새 LoRA를 함께 사용할 수 있습니다. 수정: 학습 전에 입력 지문을 대조하고 변경된 실험은 별도 디렉터리에 저장하세요.
- **MAJOR** — `shells/others/physical_aware/bench_all.sh:28`: 발견한 모든 CogVideoX LoRA에 기본 `rank=128`, `alpha=64`를 강제하므로 다른 설정으로 학습한 method의 평가가 중단됩니다. 수정: 각 LoRA의 메타데이터에서 `rank`·`lora_alpha`를 읽으세요.
- **MAJOR** — `shells/others/physical_aware/vjs_guidance.sh:35`: 새 `MD`가 아직 없으면 경로 검증을 생략하여, 상위 디렉터리의 symlink를 통해 `workdir/` 밖에 결과를 쓸 수 있습니다. 수정: 존재 여부와 무관하게 해석된 출력 경로를 생성 전에 검증하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:275`, `shells/others/physical_aware/cog_method.sh:36`: 학습 산출물인 LoRA·`resume.pt`·`conf.json`을 지정된 결과 영역 밖인 `ckpt/lora_ckpt/`에 기록합니다. 수정: 학습 출력과 참조 경로를 `workdir/` 아래로 통일하세요.
- **MAJOR** — `shells/offline/main_results/physical_aware/preflight_official.sh:119`: 기본 실행의 `TRAIN_SCALE=auto`가 사용하는 OpenVid metadata·선택 목록 대신 고정된 pilot CSV만 검사해 실제 학습 입력이 없어도 통과합니다. 수정: `_train_scale.sh`와 같은 입력 선택 조건으로 읽기 전용 검사를 수행하세요.
- **MAJOR** — `env/load.sh:22`: `docker tag` 실패를 무시하고 `[Done]`을 출력하며 성공 종료합니다. 수정: tagging 실패 시 즉시 비정상 종료하세요.
- **MINOR** — `shells/_common.sh:44`: `DRY_RUN=1 DETACH=1`에서도 디렉터리·로그·PID 파일을 만들고 자식 프로세스를 실행합니다. 수정: 모든 detach 부작용 전에 `DRY_RUN`을 검사하세요.
- **MINOR** — `shells/_runtime_env.sh:10`: 읽기 전용을 명시한 `preflight_official.sh`와 `count_openvid_clips.sh`에서도 이 초기화를 통해 HOME·cache·TMPDIR 디렉터리를 생성할 수 있습니다. 수정: 두 검사에서는 디렉터리 생성 없는 초기화 경로를 사용하세요.
- **MINOR** — `shells/offline/main_results/physical_aware/preflight_official.sh:52`: 실행기의 `pick_python`과 달리 활성 venv·Docker `python3` fallback을 생략하여 실제 실행 환경과 다른 Python을 검사합니다. 수정: 실행기와 동일한 Python 선택 함수를 재사용하세요.
- **MINOR** — `shells/others/physical_aware/_front_wan.sh:50`: `EVAL_SET=vpfirst0`을 허용하면 `limit=0`이 전체 평가로 해석되어 `vpfirst0` 폴더에 344개 결과가 저장됩니다. 수정: `vpfirst<N>`의 `N`을 실제 prompt 수 이내의 양의 정수로 검증하세요.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 4 MINOR)