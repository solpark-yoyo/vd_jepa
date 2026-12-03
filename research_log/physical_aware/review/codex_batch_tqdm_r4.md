- `utils_local/physical_aware/truncated_vjs.py:675` — **MAJOR**: 현재 clip과 manifest만 대조해, clip 재생성 후 VideoPhy가 실패하거나 중단되면 이전 PC 점수를 새 VJS와 결합할 수 있습니다. 수정: VideoPhy 점수 생성 당시의 영상 fingerprint도 현재 clip과 대조하고 불일치하거나 누락되면 중단하세요.
- `utils_local/physical_aware/truncated_vjs.py:675` — **MAJOR**: VJS의 frame 시작·끝은 비교하지만 `native_fps`는 비교하지 않아, 같은 frame 번호라도 재생 시간이 다른 clip을 허용합니다. 수정: manifest의 `fps`도 현재 score 행의 `native_fps`와 비교하세요.
- `workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:342` — **MAJOR**: `table` 단독 실행 시 manifest의 구간을 현재 VJS score 구간과 대조하지 않아 이전 구간의 PC와 새 VJS를 결합할 수 있습니다. 수정: 각 영상의 시작·끝 frame과 fps를 score 행에 비교하고 PC 산출물의 영상 fingerprint도 검증하세요.
- `workdir/_tmp/staging_leading_sgv_261127/apply.sh:32` — **MAJOR**: `--rollback`이 현재 파일을 확인하지 않고 복원해 적용 후 수정된 코드를 유실할 수 있습니다. 수정: 모든 대상의 현재 해시가 staged 버전 또는 원본과 일치하는지 먼저 확인하고 불일치하면 전체 중단하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 0 MINOR)