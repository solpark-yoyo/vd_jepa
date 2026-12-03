- `utils_local/jepa_score/measure.py:369` — **MAJOR**: 배열 파일이 없는 과거 완료 ID를 충돌 검사에서도 제외하므로, 다른 ID가 같은 `sv_name`의 배열을 쓴 뒤 중단되면 재실행 시 그 배열을 과거 ID의 결과로 인정할 수 있다. 수정: 충돌 검사는 파일 존재 여부와 무관한 모든 기록 ID와 현재 목록을 대상으로 수행한다.
- `utils_local/jepa_score/measure.py:244` — **MAJOR**: 이전 `rel()`이 실행 디렉터리 기준으로 기록한 상대 경로를 이제 `ROOT` 기준으로 해석하므로, 같은 디렉터리에서 같은 명령으로 재개해도 기존 `source.json`을 다른 소스로 판단해 중단할 수 있다. 수정: 기존 경로의 기준을 복원해 비교하고, 확인할 수 없으면 명시적 마이그레이션을 요구한다.
- `utils_local/jepa_score/measure.py:25` — **MAJOR**: 샤드 완료 후 안내대로 `--num_shards 1`을 실행해도 합본 `scores.jsonl`은 생성되지 않으며, 이 파일만 읽는 후속 코드가 실패한다. 수정: 완료 확인 후 원자적으로 합본을 만들거나 기존 `merge_scores` 실행 단계를 안내한다.
- `utils_local/jepa_score/measure.py:26` — **MINOR**: 환경의 `SHARD_ID`가 1 이상이면 `--num_shards 1`만 지정한 완료 확인 명령이 인자 검증에서 실패한다. 수정: 안내 명령에 `--shard_id 0`도 지정한다.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 1 MINOR)