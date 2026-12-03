- [utils_local/physical_aware/truncated_vjs.py:613](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/truncated_vjs.py:613), [sgv_order.py:306](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/sgv_order.py:306) — **MAJOR**: 입력 폴더나 목록 등을 읽는 중 예외가 나면 이전 표가 남으며, 이후 `truncated_vjs table`이 이전 `truncvjs_metrics.json`을 읽을 수 있습니다. 수정: 입력 읽기 실패 시에도 기존 출력을 무효화하고 실패를 명시하세요.

- [shells/others/physical_aware/leading_sgv_body.sh:28](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/leading_sgv_body.sh:28) — **MINOR**: `GPU_LOCK`의 부모 디렉터리와 잠금 파일을 `workdir/` 밖에 만들 수 있으며, 온라인 기본값도 `${HOME}/tmp/gpu4090.lock`입니다. 수정: 관련 실행들이 공유하는 GPU 잠금 경로를 `workdir/` 내부로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 1 MINOR)