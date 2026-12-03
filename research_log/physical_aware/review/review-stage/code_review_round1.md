# Code review round 1 (Codex gpt-6-astra xhigh, thread 01a1d920-1519-7243-90c0-46d675d9717a)

No CRITICAL; MAJOR 3 (interrupted B1 → B2 verdict, zero quartets reported as negative + NaN JSON, B1 budget reset on resume + GPU accounting), MINOR 5 (coverage window per video, AUROC boundary, nuisance accuracy + floor, smoke tests, sampling doc).

<details><summary>raw response</summary>

Changes are needed before using B2 as a final experimental decision. **Ground truth is correct:** labels come from IntPhys 2’s `type` column, not another model.

1. **MAJOR — Interrupted measurements can produce a positive B2 verdict.**  
   [run_B2.sh:11](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B2.sh:11) checks only that `B1.json` exists, including after B1 times out. I reproduced “예” with only 40 scored videos from a 1,012-video list: 10 complete scenes, p = 0.001953, AUROC = 1. This accidental metadata-order prefix is not the preselected stratified subset promised by the proposal.  
   **Fix:** require completion of measurement attempts for the requested B1 list before issuing the final B2 verdict. Preserve the complete-quartet filter for failed/nonfinite measurements; interrupted runs should remain incomplete.

2. **MAJOR — No evaluable scenes are reported as a scientific negative.**  
   [b2_compare.py:117](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b2_compare.py:117) returns “아니오” with zero complete quartets. It also writes `NaN` metrics, which are not valid JSON. This case is explicitly produced by an existing test.  
   **Fix:** handle zero complete quartets before analysis: report evaluation failure/insufficient data and return nonzero. Serialize undefined metrics as `null`, including undefined auxiliary statistics, with `allow_nan=False`. Update the corresponding test.

3. **MAJOR — Resuming resets the advertised B1 budget.**  
   [run_B1.sh:25](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B1.sh:25) grants another 18 hours on every invocation. Two resumed runs can consume 36 hours despite the proposal’s ≤18-hour B1 allocation. Additionally, [GPU accounting](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/_todo_common.sh:34) counts visible devices rather than devices used: an unset `CUDA_VISIBLE_DEVICES` records zero hours even when measurement uses CUDA.  
   **Fix:** retain cumulative measurement time per B1 output and subtract it from the remaining allocation on resume. Account for the actual measurement device, keep the Debug allocation separate, and report cumulative usage.

4. **MINOR — Coverage checks the wrong window for some real pairs.**  
   [b1_coverage.py:56](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b1_coverage.py:56) derives both videos’ coverage from the Possible video alone. All Main headers show lengths ranging from **635–938 frames**, with **61 pairs of unequal length**. For `CameraSolidity/153/BasketBallCourt_0`, pair 1, divergence is frame 202; the Possible window is `[202,441]`, but the Impossible window is `[204,443]`. The code incorrectly includes this pair in the onset-in-window subgroup.  
   **Fix:** calculate and record both windows; require onset inside both for that subgroup. Regenerate coverage files and correct the uniform-636-frame claim.

5. **MINOR — The inclusive AUROC threshold rejects its boundary.**  
   [b2_compare.py:96](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b2_compare.py:96) evaluates `abs(0.6 - 0.5)` as `0.09999999999999998`. I reproduced rejection with AUROC exactly 0.60, significant sign test, and agreeing directions.  
   **Fix:** compare directly against the bounds: `au >= 0.5 + min_gap or au <= 0.5 - min_gap`. Add boundary cases for 0.40 and 0.60.

6. **MINOR — Promised auxiliary diagnostics are incomplete.**  
   [b2_compare.py:99](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b2_compare.py:99) reports only sign summaries for pixel statistics, omitting their paired ranking accuracy and scene-bootstrap CI. Neither shell invokes the promised spectral-floor diagnostic.  
   **Fix:** apply the existing paired-accuracy/bootstrap calculation to each nuisance statistic. Run the existing `analyze.py floor` diagnostic on the evaluated scores and include its output in the B2 report.

7. **MINOR — Smoke excludes the new experiment tests.**  
   [RUN.sh:20](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/RUN.sh:20) tests only `utils_local/jepa_score/tests`.  
   **Fix:** add `utils_local/todo261105/tests` to that pytest invocation.

8. **MINOR — The documented sampling interval differs from actual sampling.**  
   [videos.py:99](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/jepa_score/videos.py:99) produces `[198,214,…,422,437]` for a 636-frame video: fourteen 16-frame gaps and one 15-frame gap. The plan calls this a fixed native interval of 15.  
   **Fix:** document the actual reused `linspace` sampling rule and distinguish its nominal `fps=4` argument from fixed-stride sampling.

Otherwise, the frozen fp32 encoder, mean-token Jacobian score, epsilon floor, quartet identities, tie-aware AUROC, two-sided sign test, direction agreement, and seeded scene bootstrap match the proposed method. B3/B4 are appropriately left unimplemented.

Validation included shell/Python syntax checks, all seven existing TODO test functions with file I/O redirected to memory, targeted counterexamples, all Main video headers, and decoding the 61 unequal-length pairs. No files were changed. H100 runtime and peak VRAM remain unverified.
</details>
