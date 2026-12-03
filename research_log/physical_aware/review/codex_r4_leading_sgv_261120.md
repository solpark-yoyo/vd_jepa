- `utils_local/physical_aware/sgv_order.py:139` — **MINOR** — PyAV 15에서 색상 태그가 있는 영상은 `measure`의 `videos.to_rgb()`와 다른 색으로 잘려 PC 입력이 달라질 수 있음; 같은 변환 함수를 쓰고 clip 재개 지문에 변환 버전을 포함할 것.
- `shells/others/physical_aware/leading_sgv_body.sh:45` — **MINOR** — online 기본 `GPU_LOCK`의 부모 `${HOME}/tmp`가 없고 `TMPDIR=/tmp`이면 첫 GPU 단계의 `flock`이 실패함; 잠금 파일의 부모를 실행 전에 만들 것.
- `utils_local/physical_aware/sgv_order.py:9` — **MINOR** — caption을 VideoPhy **PC** 입력으로 설명하지만 공식 PC 프롬프트는 caption을 사용하지 않음; caption은 SA에만 쓰인다고 설명을 고칠 것.

VERDICT: REVISE (0 CRITICAL, 0 MAJOR, 3 MINOR)