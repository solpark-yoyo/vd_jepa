- [utils_local/jepa_reward/gen.py:277](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/gen.py:277) — **MAJOR** — 기존 `k % N` 방식으로 생성한 영상을 재개 시 그대로 유지하므로, 같은 `batch_size`여도 이전 batch 구성의 영상과 새 block 구성의 영상이 섞인다. **수정:** shard 배정 방식의 버전을 기록하고 이전 다중 shard 결과는 재생성하도록 하세요.
- [utils_local/physbench/videophy_eval.py:324](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/videophy_eval.py:324) — **MAJOR** — 기존 `k % N` 방식의 점수를 그대로 가져와 새 block 구성의 점수와 섞을 수 있다. **수정:** 평가 지문에 shard 배정 방식의 버전을 포함하고 이전 다중 shard 점수는 재평가하도록 하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 0 MINOR)