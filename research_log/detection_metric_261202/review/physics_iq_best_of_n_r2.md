- `utils_local/physical_aware/physics_iq_best_of_n/physics_iq_best_of_n.py:113` — **MAJOR**: 합산과 bootstrap에서 공식 함수가 적용하는 variance 및 최종 점수 반올림을 생략해, 0 근처의 CI와 셸 헤더의 판정이 공식 점수 기준과 달라질 수 있음. 수정: 각 bootstrap 표본에 공식 반올림과 clipping을 동일하게 적용.

- `utils_local/physical_aware/physics_iq_best_of_n/physics_iq_best_of_n.py:170` — **MAJOR**: `table` 단독 실행은 현재 실제 영상·mask·공식 코드의 지문을 재계산하지 않아, 이들이 변경된 뒤에도 이전 평가값을 사용함. 수정: 현재 `scene_fp`와 `code_fp`를 재계산해 검증하거나 `eval` 검증을 강제.

- `shells/online/exp_add/detection_metric/physics_iq_best_of_n/verifier_bon_improves_physics_iq.sh:51` — **MAJOR**: `SKIP`이 실행 간 유지되지 않고 `table`은 기존 CSV를 모두 읽으므로, `geo_dinov3`을 건너뛴 뒤 `table`만 재실행하거나 `SCORE_METRICS`를 줄이면 이전 점수가 다시 포함될 수 있음. 수정: 이번 실험의 metric 목록과 skip 상태를 저장하고 표 작성 시 검증.

- `utils_local/physical_aware/detection_metric/score.py:470` — **MAJOR**: 수동 다중 shard 재실행은 기존 CSV를 무효화하거나 병합하지 않아, 항목이 갱신된 뒤에도 다른 소비자가 오래된 CSV를 읽을 수 있음. 수정: shard 실행 전 CSV를 무효화하고 모든 shard 완료 후 입력 SHA를 검증해 병합.

- `utils_local/physical_aware/detection_metric/verifier_time_cost.py:74` — **MAJOR**: 기존 metric JSON을 측정 조건 확인 없이 함께 집계하고 GEOPHYS는 영상 수만 확인해, 다른 영상·GPU의 시간을 같은 표와 ensemble에 섞을 수 있음. 수정: 요청한 metric만 읽고 영상 ID·해시·순서와 GPU 등 공통 조건을 검증.

- `utils_local/physical_aware/detection_metric/verifier_time_cost.py:54` — **MAJOR**: VoE `step`을 측정 대상 일부로 결정하지만 `score.py`는 전체 목록의 최단 영상으로 결정하므로 실제 점수 실험과 window 수 및 비용이 달라질 수 있음. 수정: 전체 목록으로 `step`을 정하거나 점수 실험의 값을 전달.

- `utils_local/physical_aware/detection_metric/verifier_time_cost.py:55` — **MAJOR**: 시간 측정은 GEOPHYS의 `direct`만 계산하지만 실제 `score.py` 기본 실행은 `direct,hf`를 모두 계산하므로 실행 비용을 과소 측정함. 수정: 점수 실험과 동일한 `preps` 및 실행 조건으로 측정.

- `utils_local/physical_aware/physics_iq_best_of_n/gen.py:88` — **MAJOR**: 직접 실행 시 `--exp`에 임의 경로를 허용하며, `official_eval.py`와 표 작성기 및 `scenes.py`의 `--out`도 같은 제한이 없어 결과를 `workdir/` 밖에 쓸 수 있음. 수정: 모든 결과 경로의 정규화된 실제 경로가 `workdir/` 아래인지 쓰기 전에 검증.

- `utils_local/physical_aware/detection_metric/verifier_time_cost.py:107` — **MINOR**: `--n 0` 또는 음수 `--warmup`을 허용해 빈 측정값의 NaN을 저장하거나 워밍업 횟수를 잘못 적용함. 수정: `n >= 1`, `warmup >= 0`을 검증하고 비유한 JSON 값을 거부.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 1 MINOR)