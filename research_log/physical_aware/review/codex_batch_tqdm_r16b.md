- `utils_local/physical_aware/truncated_vjs.py:812` — **MAJOR**: `conf`에는 `motion_clips_dir`의 경로만 저장되므로 클립 내용이 바뀌어도 재개 시 기존 motion 및 partial correlation 결과를 그대로 사용합니다. 수정: 대상 motion 클립의 SHA를 `conf`에 포함해 변경 시 재계산하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 0 MINOR)