- **MAJOR** — `shells/online/physical_aware/run_B11.sh:11`, `shells/offline/physical_aware/run_B11.sh:9`: 같은 영상을 공유하는 짝들을 독립 이항 표본으로 취급해 유의성을 과장합니다. 재현 예에서 72/120 일치는 이항 p=0.035로 `예`지만 정확 순열 p=0.080입니다. **수정:** 판정에 prompt 내 순열 검정을 사용하고 헤더도 함께 변경하세요.

- **MAJOR** — `shells/common/physical_aware/B11.sh:77`: 복사 도중 중단되면 불완전한 목적지 MP4를 `cp -n`이 계속 건너뛰며, 복사 실패도 확인하지 않습니다. **수정:** 임시파일에 복사한 뒤 원자적으로 교체하고 기존 파일의 checksum과 종료코드를 검사하세요.

- **MAJOR** — `shells/common/physical_aware/_todo.sh:31`: 설정 불일치나 가중치 누락으로 `die`하면 `finish`가 기존 `eval/B11.json`을 `실패`로 덮어씁니다. **수정:** 사전 검사 실패는 기존 판정 파일을 보존하고 별도로 기록하세요.

- **MAJOR** — `shells/common/physical_aware/B11.sh:68`: 호출하는 `measure.py:321`은 영상 내용의 지문 없이 ID만으로 완료 여부를 판단하므로, 같은 이름으로 교체·재생성된 영상에 이전 VJS를 재사용합니다. **수정:** 영상별 checksum을 저장하고 변경된 영상의 점수를 무효화하세요.

- **MINOR** — `shells/common/physical_aware/_todo.sh:35`: ROOT로 이동한 뒤 상대 경로 `$0`으로 재실행하므로, 스크립트 폴더에서 `DETACH=1 bash run_B11.sh`로 실행하면 자식이 파일을 찾지 못합니다. **수정:** `cd` 전에 실행 파일의 절대 경로를 확보하세요.

- **MINOR** — `shells/online/physical_aware/run_B11.sh:28`, `shells/common/physical_aware/B11.sh:27`: `DRY_RUN=1`에서도 `_cfg.sh:16`의 `mkdir`이 실행되고, 현재 Bash의 `<<<`는 임시파일 생성을 시도합니다. **수정:** dry-run에서 디렉터리 생성을 차단하고 임시파일 없는 배열 파싱을 사용하세요.

- **MINOR** — `shells/common/physical_aware/B11.sh:40`, `shells/common/physical_aware/B11.sh:52`: 기본 lock은 `~/tmp/gpu4090.lock`에 생성되며, Python bytecode와 matplotlib cache도 `workdir/` 밖에 기록될 수 있습니다. **수정:** lock·임시파일·cache 경로를 `workdir/`로 지정하고 bytecode 생성을 비활성화하세요.

- **MINOR** — `shells/common/physical_aware/_todo.sh:57`: `gpu_hours`와 연구 노트의 `GPU-h`가 CPU 작업·lock 대기까지 포함한 전체 경과시간으로 계산되어, B11이 별도로 계산한 `gpu_hours_stage`와 불일치합니다. **수정:** B11의 GPU 시간 보고에는 `stage_times.csv`의 `gpu_sec` 합계를 사용하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 4 MINOR)