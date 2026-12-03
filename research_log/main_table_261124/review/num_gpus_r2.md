- `utils_local/physical_aware/wmreward_bon.py:283` — **MAJOR**: 영상의 크기와 앞뒤 1 MiB만 비교하므로 중간 내용이 바뀐 후보에 이전 surprise를 재사용할 수 있다. 수정: score·merge·선택 검증에 영상 전체 SHA-256을 사용하고 기존 부분 지문 점수를 무효화한다.
- `utils_local/physical_aware/wmreward_bon.py:255` — **MAJOR**: scorer 조건에 실제 소스 내용이 없어 미커밋 공식 코드 수정이나 wrapper 전처리 변경 후 이전 점수와 새 점수가 섞일 수 있다. 수정: scorer와 wrapper의 소스 해시를 조건에 포함한다.
- `shells/others/physical_aware/vjs_bon_body.sh:125` — **MAJOR**: VideoPhy 평가 코드가 바뀐 뒤 재개하면 기존 점수와 새 코드의 점수가 섞일 수 있다. 수정: `videophy_eval.py`에서 기존 `code_id`를 현재 값과 비교하고 다르면 중단한다. VideoPhy-2에도 적용한다.
- `shells/others/physical_aware/vjs_bon_body.sh:45` — **MAJOR**: 같은 후보 묶음의 두 번째 실행이 lock에 실패하면 `die → finish`가 첫 실행의 판정 JSON을 `실패`로 덮어쓴다. 수정: 로그·상태 기록 전에 lock을 획득하고 실패 시 `finish` 없이 종료한다.
- `shells/others/physical_aware/vjs_bon_body.sh:44` — **MAJOR**: 서로 다른 `seed_stride`의 실행은 POOL lock이 다르지만 arm 결과와 판정 경로를 공유하므로 동시에 실행하면 조건 검사와 결과 쓰기가 충돌할 수 있다. 수정: 공유 arm·판정 경로도 기록 전에 공통 lock으로 보호한다.
- `shells/others/physical_aware/_todo.sh:46` — **MAJOR**: `DETACH=1`은 `TODO_RUN_LOCK` 획득 전에 공유 로그를 열고 성공을 보고하므로 중복 실행이 로그를 건드린다. 수정: detach와 로그 열기 전에 lock을 확보하거나 자식의 lock 획득 결과를 부모가 확인한다.
- `shells/others/physical_aware/vjs_bon_body.sh:100` — **MAJOR**: 공백이 있는 ROOT에서 `B24_GPU_LOCKS`가 단어별로 쪼개져 실제 GPU lock을 잡지 못할 수 있다. 수정: GPU 번호를 순회하며 인용된 lock 경로를 각각 조립하고 `flock` 실패를 처리한다.
- `shells/others/_common.sh:10` — **MINOR**: 불러오는 `_runtime_env.sh`가 `~/.cache`, `~/tmp` 또는 `/tmp`에 디렉터리를 만든다. 수정: ROOT를 먼저 정하고 기본 cache와 임시 경로를 `workdir/` 아래에 둔다.
- `shells/others/physical_aware/vjs_bon_body.sh:138` — **MINOR**: GPU 수를 바꿔 재개하면 누적 단계 시간 전체에 마지막 GPU 수를 곱해 GPU-h를 잘못 기록한다. 수정: 단계별 GPU 수를 저장하고 각 행의 `gpu_sec × GPU 수`를 합산한다.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)