# Code review round 2 (Codex gpt-6-astra xhigh, same thread; model checked in rollout turn_context)

Round-1 findings: 5 resolved, 3 partial. No CRITICAL. New/remaining: MAJOR 2 (B2 gate not tied to the selected B1 output; INT/TERM skipped the budget write), MINOR 2 (old coverage csv on resume; GPU-hour accounting).

## Fixed after round 2 (max 2 rounds reached; not re-reviewed by Codex)
- run_B2.sh: checks the selected ${B1_OUT}: progress.json status completed and every listed video has a record, else exit 3 (FORCE=1 overrides). Verified: SPLIT=Main without a Main B1 run → exit 3.
- run_B1.sh: save_budget() in normal end, time cap and the INT/TERM trap (once); criterion carries measure_hours_total. Note: bash runs the trap after the foreground measure returns, so Ctrl-C (INT to the whole group) is the way to stop.
- b1_coverage.py: an existing csv with another header stops with an instruction to regenerate.
- _todo_common.sh gpu_count(): GPU_N set by the shell (B1 = 1 on cuda, 0 on cpu; B2 = 0).
- Verified on the server: 8 unit tests pass; CPU run_B1.sh exit 0, run_B2.sh exit 0.

<details><summary>raw response</summary>

**Five findings are resolved; three are partially resolved.** No CRITICAL issue found. Ground-truth labels still correctly come from IntPhys 2 metadata.

| Round-1 finding | Status |
|---|---|
| 1. Interrupted measurement can pass B2 | **Partial:** blocks the latest failed/interrupted B1 result, but can accept another run’s successful result. |
| 2. Zero quartets and invalid JSON | **Resolved:** exit 6, “판단 불가,” and strict JSON. |
| 3. Cumulative budget and GPU accounting | **Partial:** normal completion/timeouts accumulate usage; interruptions and reporting remain problematic. |
| 4. Unequal-length coverage | **Partial:** correct for fresh CSVs; existing CSVs break on resume. |
| 5. Inclusive AUROC boundary | **Resolved:** both 0.40 and 0.60 tests pass. |
| 6. Missing auxiliary diagnostics | **Resolved:** nuisance paired accuracy/CI and the floor command are implemented. |
| 7. Smoke excludes TODO tests | **Resolved:** both test directories are included. |
| 8. Sampling documentation | **Resolved:** documents the actual `linspace` rule. |

The remaining defects are:

1. **MAJOR — B2’s completion gate is not specific to the selected run.**  
   [run_B2.sh:11](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B2.sh:11) accepts the shared `B1.json`. After a successful Debug pilot, starting Main with `DETACH=1` leaves that Debug success in place while Main runs. B2 can therefore analyze incomplete Main scores without `FORCE=1`. I reproduced the gate accepting Debug completion and the classifier returning “예” for 40/1,012 Main videos.

   **Fix:** check completion of the selected `B1_OUT`, using its `progress.json`, and verify that every currently listed video has a measurement record. Error records may count as attempted; nonfinite quartets should still be excluded.

2. **MAJOR — INT/TERM bypasses the cumulative budget update.**  
   The [signal trap](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/_todo_common.sh:49) exits before the [budget write](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B1.sh:38). Thus, stopping and resuming loses the interrupted invocation’s consumed time. Both INT and TERM reproduced this behavior.

   **Fix:** put budget persistence in a finalizer that runs on normal completion and interruption, guarded so it records an active measurement exactly once.

3. **MINOR — Existing coverage CSVs retain wrong results and corrupt appended rows.**  
   [b1_coverage.py:42](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b1_coverage.py:42) accepts the previous ten-column format, skips its cached pairs, and appends thirteen-column rows beneath its old header. I reproduced the previously incorrect CameraSolidity pair remaining `in_window=1`; a newly appended valid pair was parsed as `in_window="437"` and excluded by B2.

   **Fix:** check the existing header before resuming. Reject the old format with an instruction to regenerate the derived coverage CSV and summary. No compatibility framework is needed.

4. **MINOR — GPU-hour reporting still uses visibility and per-invocation time.**  
   [gpu_count()](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/_todo_common.sh:31) returns two for `CUDA_VISIBLE_DEVICES=0,1`, although measurement uses one device. B2 also reports a GPU when `DEVICE` is unset despite being CPU-only. `finish()` still reports only the current invocation’s elapsed time.

   **Fix:** account for B1’s actual single CUDA device, report zero GPU usage for B2, and populate B1’s cumulative measurement GPU-hours from the budget record.

All eight TODO test functions passed with file I/O redirected to memory; generated analysis JSON passed strict parsing. I also checked syntax, fresh/resumed coverage, and the shell gate/signal paths. No files were changed; H100 execution was not repeated.
</details>
