- `shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh:143` — **MAJOR**: 지문은 resolver가 선택한 VideoREPA를 해시하지만 현재 평가기는 옛 경로의 코드를 실행해, 다른 코드의 평가 결과를 재사용할 수 있습니다. **수정:** `pending`의 `videophy_eval.py` 변경을 B19 변경과 함께 적용하세요.
- `shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh:143` — **MAJOR**: `eval_code()`에 `utils_local/common/baselines.py`가 빠져 resolver나 호환성 로직이 바뀌어도 완료된 평가를 재사용합니다. **수정:** 해당 파일의 SHA를 지문에 포함하고 구판 호환도 검증된 SHA 쌍으로 제한하세요.
- `utils_local/physbench/phygenbench_eval.py:197` — **MAJOR**: single 단계의 최종값만 검사하므로 공식 코드의 후보 점수에 NaN이 있어도 `max()`가 이를 버리면 정상 점수로 통과할 수 있습니다. **수정:** 후보별 retrieval 및 평가 점수를 계산할 때마다 유한성을 검사하세요.
- `utils_local/physbench/vrepa_gen.py:274` — **MAJOR**: 출력 경로에 `workdir/` 경계 검사가 없어 생성 결과와 기록을 임의 위치에 쓰며, 지문 이관도 형제 기록을 수정할 수 있습니다. **수정:** 출력·기록 경로와 임시 파일의 실제 경로 및 symlink를 쓰기 전에 검증하세요.
- `shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh:41` — **MAJOR**: 기본 GPU lock과 `gpu_yield`의 상태·로그가 `~/tmp`에 기록됩니다. **수정:** 다른 작업과의 lock 공유를 유지하면서 해당 파일을 `workdir/` 아래 공통 경로로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 0 MINOR)