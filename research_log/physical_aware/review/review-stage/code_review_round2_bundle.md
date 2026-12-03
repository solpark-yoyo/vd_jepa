# Code review — round 2 (re-review after fixes)

I fixed all eight findings of round 1. Please re-review the same files (read-only) and say for each finding whether it is resolved, then report anything new. Same severity scale and the same scope limits as round 1.

Fixes:
1. run_B2.sh: `need_prev B1 must_yes` (B1 must have finished: verdict 예); timeout/interrupted B1 records "중단" and blocks B2 unless FORCE=1.
2. b2_compare.py: zero complete quartets → verdict "판단 불가", exit 6 (run_B2.sh dies with code 6); JSON written with clean() + allow_nan=False (NaN → null). Test updated.
3. run_B1.sh: cumulative measurement time per output folder in ${B1_OUT}/b1_budget.json, the timeout is the remaining time; _todo_common.sh gpu_count(): 1 GPU when CUDA_VISIBLE_DEVICES is unset and DEVICE is not cpu, 0 for DEVICE=cpu.
4. b1_coverage.py: windows computed for both videos, in_window/after_window require both; csv columns per video. Plan text: 635–938 frames.
5. b2_compare.py: |AUROC − 0.5| ≥ min_gap compared against the bounds with a 1e-12 tolerance; tests at exactly 0.6 and 0.4.
6. b2_compare.py: pixel statistics get paired accuracy + scene-bootstrap CI; run_B2.sh runs `analyze floor` on the B1 run (auxiliary, failure does not affect the verdict).
7. RUN.sh smoke includes utils_local/todo261105/tests (8 tests pass).
8. Plan/proposal document the linspace sampling (gaps 15–16).
Files: /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/RUN.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/{_todo_common.sh,_js.sh,run_B1.sh,run_B2.sh,run_B3.sh,run_B4.sh}, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/{b1_list.py,b1_coverage.py,b2_compare.py,tests/test_todo261105.py}, plan /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/EXPERIMENT_PLAN.md.
Evidence: on the server (CPU, Debug 1 scene, T=2) run_B1.sh exit 0 and run_B2.sh exit 0 with the new code (B2_detail.json valid JSON, floor diagnostic written).
