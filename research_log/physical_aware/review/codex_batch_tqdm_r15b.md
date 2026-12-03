- `utils_local/physical_aware/truncated_vjs.py:214` — **MAJOR** — `read_motion()`이 저장된 `src` 지문을 검증하지 않아 변경된 clip에 예전 움직임 값을 결합하고 partial correlation을 계산할 수 있습니다. 수정: 현재 clip의 SHA와 각 motion 행의 `src`를 대조하고 불일치하면 중단하거나 재측정하세요.
- `utils_local/physical_aware/truncated_vjs.py:851` — **MAJOR** — 선택 DB와 검증 DB의 `family`와 영상 stem만 비교하므로, 같은 장면의 다른 영상이나 이름이 바뀐 동일 영상이 독립 검증으로 표시될 수 있습니다. 수정: 원본 영상과 장면 식별자를 보존해 중복을 검사하고 겹치는 DB는 독립 검증에서 제외하세요.
- `utils_local/physical_aware/truncated_vjs.py:69` — **MAJOR** — `--out`과 `--out_dir`을 검증 없이 사용하므로 직접 실행 시 `workdir/` 밖에 결과를 쓰거나 기존 결과를 삭제할 수 있습니다. 수정: 실제 출력 경로가 `workdir/` 아래인지 쓰기·삭제 전에 검증하세요.
- `utils_local/physical_aware/truncated_vjs.py:321` — **MINOR** — 입력 목록이 비었거나 짧은 영상을 모두 제외한 상태에서 출력 파일이 아직 없으면 완료 검사 중 `FileNotFoundError`가 발생합니다. 수정: 빈 작업 목록을 명시적으로 처리하고 적절한 종료 코드를 반환하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 1 MINOR)