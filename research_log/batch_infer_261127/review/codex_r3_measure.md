- `utils_local/jepa_score/measure.py:325` — **CRITICAL** — 새 다중 GPU 실행에는 `scores.jsonl`이 없어 병합 시 `FileNotFoundError`로 실패합니다. 수정: 파일이 없으면 빈 기록으로 처리하세요.
- `utils_local/jepa_score/measure.py:472` — **MAJOR** — 다중 GPU 실행이 중단된 뒤 N=1로 재개하면 기존 shard의 완료 항목을 건너뛰면서 병합하지 않아 최종 파일에서 빠집니다. 수정: N=1 재개 시에도 기존 shard를 병합하세요.
- `utils_local/jepa_score/measure.py:347` — **MAJOR** — `scores.jsonl` 교체 후 `timing.csv` 교체 전에 중단되면 재개 시 이미 완료된 ID의 timing을 걸러 shard와 함께 삭제합니다. 수정: 두 파일의 병합을 재진입 가능하게 처리하세요.
- `utils_local/jepa_score/measure.py:333` — **MAJOR** — 기존 점수가 유한하지만 `sv` 또는 `emb`가 없어 재측정한 경우 새 점수와 timing을 버려 새 배열과 옛 기록이 짝지어집니다. 수정: 필수 산출물을 포함한 완료 판정을 사용하고 재측정 기록을 보존하세요.
- `utils_local/jepa_score/measure.py:101` — **MAJOR** — 과거 점수가 있고 배열이 빠진 항목을 재측정하다 배열만 쓴 뒤 중단되면, 파일 존재만으로 끊긴 항목을 완료 처리할 수 있습니다. 수정: 점수와 배열이 같은 측정에서 완전히 기록됐음을 확인하는 완료 표식을 사용하세요.
- `utils_local/jepa_score/measure.py:312` — **MAJOR** — `--num_gpus 0`이나 음수를 허용하고 N=1의 GPU 부족도 검사하지 않아 계약의 exit 2를 지키지 않습니다. 수정: 모든 N에 대해 양수와 가용 GPU 수를 검증하세요.
- `utils_local/common/multi_gpu.py:42` — **MAJOR** — `CUDA_VISIBLE_DEVICES`의 문자열 개수만 세므로 잘못된 장치 번호나 중복이 포함돼도 GPU 부족 검사를 통과할 수 있습니다. 수정: 실제 CUDA 가시 장치 수와 지정값을 검증하세요.
- `utils_local/jepa_score/measure.py:464` — **MAJOR** — 각 worker에 GPU 하나만 노출하면서 `--device cuda:1`을 그대로 전달해 장치 번호 오류가 나고, `--device cpu`는 GPU 계약을 벗어납니다. 수정: 다중 GPU worker의 device를 `cuda:0`으로 정규화하거나 호환되지 않는 값을 거부하세요.
- `utils_local/jepa_score/measure.py:464` — **MAJOR** — `--yield_gpu 1`에서 기존 GPU guard가 전체 GPU의 PID를 조회하므로 서로 다른 GPU의 동료 worker를 외부 작업으로 보고 75로 중단합니다. 수정: 각 worker가 담당 물리 GPU만 검사하도록 하세요.
- `utils_local/jepa_score/measure.py:247` — **MAJOR** — 과거 `source.json`의 상대 경로는 당시 작업 디렉터리 기준인데 새 ROOT 기준 문자열과 같다는 이유만으로 동일 경로로 인정해 다른 데이터의 점수를 섞을 수 있습니다. 수정: 과거 경로의 기준을 확인할 수 없으면 명시적으로 거부하세요.

VERDICT: REVISE (1 CRITICAL, 9 MAJOR, 0 MINOR)