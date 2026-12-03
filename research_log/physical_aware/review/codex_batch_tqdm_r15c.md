- `shells/others/physical_aware/truncated_vjs_body.sh:89` — **MAJOR**: `TV_GEN_WMREWARD`를 `TV_GEN_VIDEOS` 없이 주면 클립 지문 검증 없이 같은 이름의 다른 영상 점수를 결합할 수 있다. 수정: manifest가 가리키는 클립으로 WMReward 지문을 항상 검증한다.
- `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:56` — **MAJOR**: 다중 GPU 설정을 받지만 A6000 online 진입 셸들은 GPU 번호 하나만 허용해 이 기능을 사용할 수 없다. 수정: 진입 셸에서 GPU 목록을 허용하고 각 GPU의 lock을 획득한다.
- `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:79` — **MAJOR**: 다중 GPU 단계에서 `stage`는 `GPU_LOCK` 하나만 잡으므로 다른 실행과 개별 GPU 사용이 겹칠 수 있다. 수정: 사용할 GPU별 lock을 정해진 순서로 모두 획득한다.
- `utils_local/check/tests/physical_aware/test_leading_sgv_multi_gpu.py:64` — **MAJOR**: `n=3` 테스트는 진입 셸이 거부하는 GPU 목록을 넘기고 `LS_NUM_GPUS`도 지정하지 않으며, 이후 실패를 `skip`으로 숨긴다. 수정: 다중 GPU 진입 경로와 `LS_NUM_GPUS=str(n)`을 시험하고 미적용 상태 외의 실패는 실패 처리한다.
- `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:98` — **MINOR**: `gpu_hours_stage`가 GPU 단계의 경과 시간만 합산해 다중 GPU 사용량을 과소 계산한다. 수정: 단계별 GPU 수를 기록하고 경과 시간에 곱해 합산한다.
- `utils_local/check/fake_gpu_worker.py:28` — **MINOR**: `value`가 없거나 숫자가 아닌 행도 완료로 간주해 이후 재개가 계속 병합 실패할 수 있다. 수정: 완료 조건에 `SH.finite_keys(r, ("value",))`를 추가한다.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 2 MINOR)