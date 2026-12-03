- **MAJOR** — `utils_local/physical_aware/b11_violate.py:155`: 기존 `results_dir`에 새 `record_dir`로 실행하면 변경된 `frac`를 기록하면서 이전 MP4를 그대로 재사용합니다. **수정:** 설정 지문이 없는 기존 출력은 재사용하지 말고 중단하세요.
- **MAJOR** — `utils_local/physical_aware/b11_violate.py:153`: `a/same.mp4`, `b/same.mp4`가 같은 출력·지문 키로 합쳐져 두 번째 영상이 누락됩니다. **수정:** 쓰기 전에 basename 중복을 거부하거나 고유 출력 ID를 사용하세요.
- **MAJOR** — `utils_local/physical_aware/b11_violate.py:152`: 재개 지문에 `prompt_id`, `seed`, `prompt`가 없어 이 값만 변경하면 기존 영상의 메타데이터를 다른 조건으로 덮어씁니다. **수정:** 원본 경로와 목록의 모든 식별·조건 필드를 지문에 포함하세요.
- **MAJOR** — `utils_local/physical_aware/b11_violate.py:66`: 전체 시간의 움직임으로 고른 고정 상자가 `t0` 이후 물체를 놓쳐 `vanish`가 원본과 동일해질 수 있습니다(17프레임 수평 이동으로 재현). **수정:** 소실 시점의 대상 마스크를 사용하고, `test_b11.py:134`에서 단순 픽셀 변화 대신 실제 소실과 무변형 여부를 검증하세요.
- **MINOR** — `utils_local/physical_aware/b11_violate.py:36`: 허용된 `T=17, frac=0.99`에서 `k=T`가 되어 `freeze` 인덱스가 18개로 늘어나 실패합니다. **수정:** `T=1`을 별도 처리하고 `k≤T−1`을 보장하세요.
- **MINOR** — `utils_local/physical_aware/b11_violate.py:86`: fps를 정수로 반올림하여 29.97 fps 원본을 30 fps로 저장하므로 재생 시간이 달라집니다. **수정:** 원본의 유리수 frame rate를 보존하세요.
- **MINOR** — `utils_local/physical_aware/b11_violate.py:184`: 메타데이터를 전체 작업 종료까지 메모리에만 보관하여 중단 후 재개하면 이미 저장된 영상의 `viol_log.csv` 항목이 영구 누락됩니다. **수정:** 영상별 메타데이터를 즉시 저장하고 재개 시 누락 항목을 복구하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 3 MINOR)