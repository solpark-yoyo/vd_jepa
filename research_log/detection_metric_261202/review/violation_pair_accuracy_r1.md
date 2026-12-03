- **MAJOR** `utils_local/physical_aware/detection_metric/score.py:90` — VOneNet의 Gabor 필터 채널은 무작위로 초기화되지만 모델 생성 전에 seed를 고정하지 않아 실행과 GPU shard마다 다른 모델을 사용할 수 있다. 수정: 모델 생성 전에 seed를 고정하고 조건에 기록한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/score.py:333` — VOneNet forward에 영향을 주는 `GEOPHYS_SEED`가 재개 조건에 없어 seed를 바꾼 뒤 이어 실행하면 서로 다른 조건의 점수가 섞인다. 수정: seed를 `condition.json`에 저장하고 재개 시 비교한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/score.py:331` — checkpoint의 크기만 비교하므로 같은 크기의 다른 가중치로 교체해도 기존 점수를 재사용한다. 수정: checkpoint 내용 해시를 저장하고 변경 시 재계산한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:132` — `meta.json`만 있으면 입력 영상, 점수 또는 설정이 바뀌어도 기존 공식 투표 store를 재사용한다. 수정: 입력과 설정의 해시를 검증하고 변경 시 store를 재생성한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:225` — 판정은 단순 장면 평균의 CI를 집계 기준이 다르다고 명시된 논문 값과 비교하며, 기본 실행은 3개 backbone인데도 4개 backbone 논문 값과 비교한다. 수정: 논문과 동일한 집계와 backbone 조건을 확인한 경우에만 재현 판정을 계산한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:66` — `NaN`만 거부하므로 무한대 점수 차이를 정답 또는 오답으로 조용히 처리한다. 수정: 입력 점수와 차이에 `np.isfinite` 검사를 적용한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:222` — `--datasets intphys2,likephys`처럼 순서를 바꾸면 헤더와 달리 논문 행은 고정 순서로 작성되어 값이 잘못된 열에 들어간다. 수정: 논문 행도 요청된 데이터셋 순서로 구성한다.
- **MAJOR** `utils_local/physical_aware/detection_metric/score.py:243` — FPS가 0인 영상은 `resample_idx`에서 무한 반복한다. 수정: 자동 step 계산과 영상 로딩 모두에서 FPS가 양수이고 유한한지 검사한다.
- **MAJOR** `shells/online/exp_add/detection_metric/violation_pair_accuracy/voe_detects_violations_like_geophys.sh:19` — `VPA_EXP`를 검증하지 않아 결과와 로그를 `workdir/` 밖에 쓸 수 있으며, Python의 `--record`, `--results`, `--eval`도 경로 제한이 없다. 수정: 각 출력 경로를 정규화해 `ROOT/workdir/` 아래인지 검증한다.
- **MAJOR** `shells/online/exp_add/detection_metric/violation_pair_accuracy/voe_detects_violations_like_geophys.sh:25` — 다른 디렉터리에서 상대 경로로 실행하고 `DETACH=1`을 쓰면 `cd` 이후 자식이 원래의 상대 `$0`를 찾지 못하지만 부모는 성공을 보고한다. 수정: `cd` 전에 스크립트 절대 경로를 구해 detach에 사용한다.
- **MINOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:110` — 양수 없이 동점인 backbone이 있으면 해당 상한을 0점으로 계산해 실제 최고 backbone의 0.5점보다 낮아질 수 있다. 수정: backbone별 `correct` 값의 최댓값을 사용한다.
- **MINOR** `utils_local/physical_aware/detection_metric/violation_pair_accuracy.py:232` — `--n_boot`을 변경해도 결과 설명에는 bootstrap이 1000회라고 표시된다. 수정: 실제 `a.n_boot` 값을 출력한다.
- **MINOR** `shells/online/exp_add/detection_metric/violation_pair_accuracy/voe_detects_violations_like_geophys.sh:28` — GPU lock 부모 디렉터리가 없는 환경에서는 scoring 전에 lock 파일 열기가 실패한다. 수정: lock 디렉터리를 먼저 생성한다.
- **MINOR** `shells/online/exp_add/detection_metric/violation_pair_accuracy/voe_detects_violations_like_geophys.sh:13` — 불러오는 `_runtime_env.sh`가 일반 실행 시 `HOME/.cache`와 `HOME/tmp`를 생성할 수 있어 작업 폴더 밖에 쓴다. 수정: 공통 스크립트를 불러오기 전에 cache와 임시 경로를 `workdir/` 아래로 지정한다.

VERDICT: REVISE (0 CRITICAL, 10 MAJOR, 4 MINOR)