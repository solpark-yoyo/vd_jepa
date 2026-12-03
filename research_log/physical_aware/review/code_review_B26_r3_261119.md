- **MAJOR** — `utils_local/physical_aware/b26_lowvram.py:254`: `model_key`·`data_root` 생략 시 출처 검증을 건너뛰며, `source.json`만 있으면 그 안의 `data_root`도 검사하지 않아 다른 데이터 기준값으로 `예`가 나옵니다. **수정:** 출처 정보를 필수로 확보하고 정확·arm의 데이터 경로와 checkpoint 지문을 모두 대조하세요.
- **MAJOR** — `utils_local/physical_aware/b26_lowvram.py:243`: 정확 기준값의 `train_T`를 무시해 서로 다른 프레임으로 계산한 VJS도 비교·통과시킵니다. `preprocess` 불일치도 사전 검사에서는 통과하여 GPU 측정을 모두 마친 뒤 실패합니다. **수정:** `measure.condition_of`에 기반한 전체 입력 조건 검증을 `check_only` 반환 전에 수행하세요.
- **MAJOR** — `utils_local/physical_aware/b26_lowvram.py:113`: `repair_tail` 전에 완료 목록을 계산하고 timing의 일부 필드만 검사하므로, 기존 score와 잘린 timing 행이 있으면 재측정 없이 `completed`로 종료합니다. **수정:** 복구·전체 행 검증 후 완료 여부를 계산하고, score·timing을 단위별 `tmp → rename`으로 함께 확정하세요.
- **MINOR** — `shells/others/physical_aware/_todo.sh:71`: JSON을 `printf`로 조립하면서 `TODO_NAME` 등을 이스케이프하지 않아 `TODO_NAME='VJS "bf16"'`만으로 판정 JSON이 깨집니다. **수정:** 문자열 필드를 `json.dumps`로 직렬화한 뒤 원자적으로 저장하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 1 MINOR)