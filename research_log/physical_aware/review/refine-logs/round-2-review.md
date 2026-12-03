# Round 2 Review (Codex gpt-6-astra xhigh, same thread 01a1d8ff…; an earlier attempt ran on gpt-6.1-sol/low by mistake and was discarded: .codex_r2_invalid_wrong_model.jsonl)

- Overall 6.75/10, verdict REVISE (PF 8, MS 7, CQ 6, FL 8, Fe 5, VF 6, VR 6)

<details><summary>raw response</summary>

**Verdict: REVISE. Overall score: 6.75/10**, up from 5.75 in round one.

The **Problem Anchor is preserved**. The dominant contribution is sharper, the shared training pipeline is simpler, and the foundation-model choices remain appropriate. The revision improves the detector substantially, but the reward stages still lack an operational evaluator and trustworthy contrastive-pair construction.

**Calibration: none.** No curated good/bad exemplar set was available. The remaining gap to READY is a demonstrably meaningful reward signal, executable downstream evaluation, and a credible budget for the complete experiment.

| Dimension | Score | Weight | Assessment |
|---|---:|---:|---|
| Problem Fidelity | 8/10 | 15% | Physical disappearance restores B4’s intended target. |
| Method Specificity | 7/10 | 25% | B3 now has an explicit objective and control; evaluation and eligibility interfaces remain open. |
| Contribution Quality | 6/10 | 25% | One clear hypothesis, but its distinction from existing prediction-error methods remains untested. |
| Frontier Leverage | 8/10 | 15% | Frozen V-JEPA and cached reward-weighted adaptation are appropriate. |
| Feasibility | 5/10 | 10% | Budget planning improved; total execution cost and offline dependencies remain unresolved. |
| Validation Focus | 6/10 | 5% | Direction agreement works, but quartet enforcement and coverage interpretation have defects. |
| Venue Readiness | 6/10 | 5% | A stronger research pilot; the central reward claim is still incompletely specified. |

**Verified improvements**

I independently exercised the current B2 entry point with synthetic inputs. The original direction-disagreement example now returns **“no”**. Strong positive and negative effects produce the correct reward signs, and an incomplete scene is excluded when complete scenes also exist. Within-prompt weighting, an unweighted-LoRA control, and keeping the coverage subset secondary are meaningful improvements.

**Remaining action items**

1. **CRITICAL — Make B3’s independent endpoint executable.**  
   *Method Specificity / Venue Readiness*

   “Object-persistence violations” names the desired outcome, but the [revised proposal](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/round-1-refinement.md:30) still leaves its evaluator and offline availability undecided. Without that interface, B3 cannot establish success.

   Specify the evaluator, inputs, tracking/occlusion rules, failure handling, and aggregate metric before training. Fix the candidate count, score scaling/temperature, generator configuration, and LoRA settings sufficiently to estimate cost. Within-prompt softmax removes cross-prompt offsets; it does not remove motion or appearance confounds among candidates.

   Use a small predefined portion of the generated cache to check reward ordering against that independent endpoint. If ordering fails there, report a transfer failure within B3 before spending the remaining budget on fine-tuning.

2. **CRITICAL — Strengthen B4 eligibility and isolate the physical intervention.**  
   *Problem Fidelity / Method Specificity*

   Visibility in the first and last sampled frames does not establish that the positive clip preserves the object in between. Background replacement can also introduce artifacts that dominate the score margin.

   Require a continuous, valid object track over the relevant interval, with the object inside the frame and unoccluded at the disappearance. Specify an available tracking/background-replacement method. Restrict eligibility to scenes where that operation is reliable, and include a small matched compositing control that preserves the object to check whether editing artifacts drive the margin.

   Explicitly use the same eligible candidates for the B3-versus-B4 comparison. Otherwise, eligibility filtering can explain the improvement. Reporting M3 as unresolved when these conditions cannot be met is appropriate.

3. **CRITICAL — Enforce actual complete quartets.**  
   *Validation Focus*

   The [current filter](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b2_compare.py:70) infers the required scene size from the largest observed scored scene. Consequently, if every scene loses pair 2, two-video scenes become “complete.”

   In a fresh synthetic check with 40 such incomplete scenes, the program reported **40 complete scenes and verdict “yes.”** This violates the stated analysis contract.

   Require exactly the four distinct identities `{1_Possible, 1_Impossible, 2_Possible, 2_Impossible}`, each with a finite score. Add a regression case where no complete quartet survives. The expected result is zero eligible scenes and no positive decision.

4. **IMPORTANT — Treat coverage as an unvalidated proxy until checked against the actual model input.**  
   *Validation Focus*

   [Coverage detection](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b1_coverage.py:21) finds a threshold crossing in full-frame grayscale differences. It ignores crossings during the first second and checks only whether the estimated onset lies between the first and last sampled frames. It does not establish that the evidence survives cropping and temporal subsampling.

   Audit a small Debug sample against the exact cropped, sampled frames, checking that relevant before/after evidence is visible. Until then, describe the reported 19/30 as **estimated divergence inside the window**, rather than verified violation visibility. Retain the seven undetected cases as unknown. A negative Main result would remain a result about this observation configuration.

5. **CRITICAL — Replace metadata-prefix subsampling and finish the total budget.**  
   *Feasibility*

   Taking the first \(N\) scenes changes the evaluated distribution. In the local metadata, the first 50 scenes contain **32 solidity scenes and six each of the other conditions**; solidity accounts for about 29% of full Main, versus 64% of that prefix.

   Use a fixed-seed, condition-stratified sample of complete scenes, selected before scoring. Label a reduced run as a Main subset.

   The 24-hour allocation is useful, but reserve measured costs for the pilot, candidate generation, candidate scoring, both LoRA controls/treatments, B4 negative scoring, and independent evaluation. Include a stopping margin. An eight-clip pilot and a scene-count formula alone do not establish that the full method fits 48 GPU-hours.

6. **IMPORTANT — Include the reference method on the positive path.**  
   *Contribution Quality / Venue Readiness*

   Predictor surprise is currently deferred until B2 fails. A successful B2 result also needs that comparison to establish what the encoder-only quantity contributes. Applying an existing score and standard weighted fine-tuning remains an empirical hypothesis; clearer framing alone does not supply mechanism-level novelty.

   Plan the matched predictor-surprise comparison before making the positive paper-level claim, including scoring cost. If its implementation or weights cannot be made available offline, explicitly limit this round’s conclusion to preliminary encoder-score evidence. Keep the frozen ViT-L constraint.

**Simplification Opportunities**

- Use one object-track interface for B3’s persistence evaluation and B4’s eligibility checks, with explicit rules for each use.
- Keep B4’s editing machinery limited to one reliable setting; retain “unresolved” if that would otherwise require a separate inpainting or tracking project.

**Modernization Opportunities: NONE.** The proposed primitives are appropriate. Additional LLM/VLM/RL components would not resolve the identified gaps.

**Drift Warning:** No fundamental problem drift remains. However, the budget-limited Main subset and object-persistence endpoint narrow the supported claims. B4 still risks measuring sensitivity to compositing artifacts unless its eligibility and intervention checks are completed.

**Verdict: REVISE.** Preserve **M0=B1, M1=B2, M2=B3 conditional on M1=yes, M3=B4**. This fresh review used source inspection, five in-memory synthetic checks, and a local metadata audit; no GPU experiments were run.
</details>
