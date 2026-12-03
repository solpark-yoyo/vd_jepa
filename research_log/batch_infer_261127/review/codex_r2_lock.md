- `shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh:21` — **MAJOR**: 기본 입력 4개를 GPU 4개에 나누므로 각 shard의 실제 배치는 1개이고, batch N을 실행하지 않아도 통과할 수 있습니다. 수정: shard마다 목표 배치 크기 이상의 입력을 배정하고 실제 배치 크기를 확인하세요.
- `shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh:43` — **MAJOR**: 고정된 `bN` 경로에서 `BC_*_BATCH`나 shard 구성을 바꿔도 완료된 결과를 재사용하므로 새 설정을 검증하지 않고 통과할 수 있습니다. 수정: 배치 크기와 shard 구성을 실행 조건으로 기록해 변경을 거부하거나 설정별 경로를 사용하세요.
- `shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh:27` — **MAJOR**: 외부 `WD_TOPIC`에 `../../..` 같은 값을 주면 결과와 로그가 `workdir` 밖에 기록될 수 있습니다. 수정: `WD_TOPIC=physical_aware`로 고정하고 정규화된 출력 경계를 검증하세요.
- `utils_local/check/batch_equiv.py:31` — **MAJOR**: latent에 NaN이 있으면 상대 차이의 최댓값이 0으로 남아 통과할 수 있고, shape가 달라도 broadcasting으로 비교될 수 있습니다. 수정: 비교 전에 양쪽 tensor의 shape와 유한성을 검사하세요.
- `utils_local/check/batch_equiv.py:24` — **MAJOR**: 양쪽에 같은 latent가 누락되면 디렉터리 목록과 `list.csv`가 각각 서로 같다는 이유로 불완전한 결과가 통과합니다. 수정: 각 `list.csv`의 예상 항목과 latent 목록이 정확히 일치하는지 검증하세요.
- `shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh:58` — **MAJOR**: `captions.csv.tmp`를 닫거나 flush하기 전에 rename하므로 중단 시 불완전한 파일이 공개될 수 있습니다. 수정: 임시 파일을 닫은 뒤 `os.replace`하세요.
- `shells/offline/exp_add/infer_batch/batch_n_matches_batch1.sh:42` — **MAJOR**: 생성 영상이 `record/b1/gen/videos`와 `record/bN/gen/videos`에 저장되고 `results/`는 비어 있어 결과물 배치 규칙을 위반합니다. 수정: 영상을 `results/` 아래에 저장하고 후속 입력 경로와 비교를 이에 맞추세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 0 MINOR)