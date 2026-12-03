- **MAJOR** `utils_local/physical_aware/b24_par.py:72` — `Popen`이 실패하면 작업 스레드만 예외로 종료되고 실행기는 종료 코드 0을 반환한다. 예외를 잡아 실패 코드를 기록하고 호출자에게 전파한다.
- **MAJOR** `shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh:30` — 다중 GPU 목록별 lock은 일부 GPU가 겹치는 다른 실행과 충돌하지 않아 동일 GPU를 동시에 사용할 수 있다. 물리 GPU마다 공통 lock을 정렬된 순서로 모두 획득한다.
- **MAJOR** `utils_local/physical_aware/wmreward_bon.py:266` — `condition.json`이 없을 때 병합 전 shard 점수는 검사하지 않아 출처를 모르는 점수를 현재 scorer 조건으로 재사용할 수 있다. 모든 shard 점수 파일을 검사하고 조건 기록이 없으면 중지한다.
- **MAJOR** `utils_local/physical_aware/wmreward_bon.py:278` — 영상의 앞뒤 1 MiB만 지문으로 사용해 중간만 바뀐 동일 크기 영상에 이전 점수를 재사용할 수 있다. 영상 전체의 SHA-256을 비교한다.
- **MAJOR** `utils_local/physical_aware/wmreward_bon.py:344` — 후보 목록 순서가 바뀌어 shard 소유권이 이동하면 이전 shard의 오래된 점수가 새 점수를 덮어써 병합이 반복 실패할 수 있다. 현재 영상 지문과 일치하는 기록만 병합하고 shard 소유권을 검증한다.
- **MAJOR** `utils_local/jepa_score/measure.py:350` — 완료 여부가 영상 이름과 유한 점수만 확인하므로 같은 경로의 영상이 교체되어도 이전 점수를 재사용한다. 영상별 콘텐츠 지문을 저장하고 변경된 항목을 재측정한다.
- **MAJOR** `utils_local/jepa_score/measure.py:355` — `--save_sv 0` 또는 `--save_emb 0`으로 측정한 뒤 해당 옵션을 켜고 재개해도 점수가 있으면 건너뛰어 요청한 산출물이 생기지 않는다. 요청된 산출물의 존재와 유효성도 완료 조건에 포함한다.
- **MAJOR** `utils_local/jepa_score/measure.py:325` — lock이 shard 번호와 개수에 종속되어 서로 다른 `num_shards` 실행이 같은 출력을 동시에 측정하고 기록할 수 있다. 출력 폴더에서 shard 구성을 공통으로 고정하고 충돌하는 실행을 차단한다.
- **MAJOR** `utils_local/jepa_reward/gen.py:216` — `--videos_dir`의 기존 영상을 파일 존재만으로 완료 처리하며 임의의 `--out`에서는 다른 생성 조건의 영상도 재사용할 수 있다. 공유 영상 디렉터리에 영상별 생성 조건을 기록하고 검증한다.
- **MINOR** `shells/others/physical_aware/_stage.sh:12` — 병렬 단계의 `gpu_sec`가 경과 시간 한 번만 기록되어 `gpu_hours_stage`를 과소계산한다. GPU별 점유 시간을 합산한다.
- **MINOR** `shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh:23` — 다중 GPU의 lock용 문자열이 이후 `CUDA_VISIBLE_DEVICES`를 덮어써 `finish`가 GPU 수를 1로 계산한다. lock 이름과 실제 GPU 목록을 별도 변수로 관리한다.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 2 MINOR)