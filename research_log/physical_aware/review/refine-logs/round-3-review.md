# Round 3 Review (Codex gpt-6-astra xhigh, thread 01a1d8ff…) — final round

- Overall 6.95/10, verdict REVISE (PF 9, MS 7, CQ 6, FL 8, Fe 5, VF 7, VR 6)

<details><summary>raw response</summary>

**Verdict: REVISE. Overall score: 6.95/10**, up from 6.75 in round two.

The **Problem Anchor is preserved**, the dominant contribution is sharper, and the architecture remains appropriately small. B1/B2 now provide a credible foundation for the detector pilot. The complete reward proposal remains below READY because essential evaluation assets are unavailable, the transfer check can accept the wrong signal, and the budget still omits required work.

**Calibration: none.** No curated reference exemplars were supplied. The remaining gap is concentrated in downstream validity and execution feasibility.

| Dimension | Score | Weight | Assessment |
|---|---:|---:|---|
| Problem Fidelity | 9/10 | 15% | Detector → conditional reward → contrastive reward remains intact; narrower claims are explicit. |
| Method Specificity | 7/10 | 25% | Interfaces are clearer, but evaluator behavior and parts of B4 remain unresolved. |
| Contribution Quality | 6/10 | 25% | A focused hypothesis; safeguards and implementation improvements do not themselves establish novelty. |
| Frontier Leverage | 8/10 | 15% | Frozen V-JEPA, cached scoring, and LoRA remain appropriate. |
| Feasibility | 5/10 | 10% | Missing offline assets and incomplete budget accounting remain material blockers. |
| Validation Focus | 7/10 | 5% | Earlier statistical defects are fixed; the new transfer check needs correction. |
| Venue Readiness | 6/10 | 5% | Suitable for a bounded detector pilot; the proposed reward contribution is not yet fully specified. |

Weighted overall: **6.95/10**.

**Verified improvements**

I ran all seven supplied test bodies against the actual entry points using in-memory file I/O. All passed, including the missing-quartet and direction-disagreement regressions. On the real Main metadata, a 50-scene sample contained **14 solidity scenes and 12 each of the other conditions**, preserved complete quartets, and reproduced identically with the same seed.

The coverage language now correctly describes a proxy. The contact-sheet implementation reconstructs the recorded frames through the model preprocessing, making the proposed visibility audit concrete. Requiring the predictor comparison on the positive path also addresses the earlier framing problem.

**Remaining action items**

1. **CRITICAL — Align the transfer check with the within-prompt training signal.**

   The [proposed pre-check](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/round-2-refinement.md:37) specifies Spearman correlation between reward and success without conditioning on prompt. Pooled correlation can be positive even when the reward ranks candidates incorrectly within every prompt.

   A synthetic example gives **pooled Spearman = +0.594**, while correlation within each of its two prompts is **−1**. Repeating such prompt groups can make the pooled association confidently positive.

   **Fix:** Select complete candidate groups for the predefined cache slice. Compute success-versus-failure ranking accuracy within each prompt, average across informative prompts, and bootstrap prompts. Specify a minimum number of informative prompts. Treat an interval spanning chance as **inconclusive**, rather than evidence that transfer fails. This directly tests the ordering used by B3’s softmax weights.

2. **CRITICAL — Turn the evaluator requirement into an operational interface.**  
   *Method Specificity / Feasibility / Venue Readiness*

   Explicitly blocking M2 when the evaluator is unavailable is sound reporting, but the evaluator remains a missing dependency. A detector and tracker also do not automatically supply the endpoint’s required distinction between **occluded**, **absent**, and **missed by the detector**. Track interpolation could conceal the disappearance being measured.

   **Fix:** Identify the actual offline implementation and define these states, confidence handling, motion criteria, and aggregation. Check a small set of known persistent, disappearing, occluded, and motionless cases before using its output. Persistence evidence should distinguish observed detections from tracker predictions.

   The endpoint supports a claim about the specified persistence behavior. A “falls onto a surface” prompt does not make this metric a test of solidity or correct collision dynamics.

3. **CRITICAL — Make B4’s control informative and its background source well defined.**

   In the [current compositing control](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/round-2-refinement.md:40), pasting the original object region back can reconstruct the original clip exactly. Its zero score margin would then occur regardless of artifacts exposed by object removal.

   **Fix:** Use a nonidentity control that applies the same mask/fill operation to a matched background region while preserving the object’s trajectory. Predefine the acceptable control effect.

   Also specify how each removed pixel obtains a valid background observation. A continuous object track does not guarantee usable background frames, particularly with camera motion. The smallest reliable implementation is to restrict eligibility to fixed-camera clips with sufficient object-free observations at the affected pixels. Keep M3 unresolved when those conditions fail.

4. **CRITICAL — Close the budget arithmetic and enforce it.**  
   *Feasibility*

   The [budget table](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/round-2-refinement.md:20) allocates:

   \[
   20+18+5+5=48\text{ GPU-h}
   \]

   This leaves no allocation for the separately listed pilot or the required predictor comparison. Lower actual consumption could accommodate them, but the table does not guarantee the stated cap.

   **Fix:** Enforce:
   \[
   t_{\mathrm{pilot}}+t_{\mathrm{reference}}+t_{\mathrm{B1}}
   +t_{\mathrm{B3}}+t_{\mathrm{B4}}+t_{\mathrm{reserve}}\le48.
   \]
   Deduct pilot and reference allocations before choosing the Main subset and candidate-cache size. Include any B3 rerun needed for the common eligible-cache comparison. The inspected B1 shell does not enforce the new time allocations; add a cumulative runtime limit and preserve a clear incomplete-run status.

5. **IMPORTANT — Keep the contribution claim tied to what the mechanism establishes.**  
   *Contribution Quality / Venue Readiness*

   The proposal now has one coherent question. Its contribution still rests on whether an existing Jacobian score supplies useful physical information and transfers into generation. Better gates establish trustworthy measurement; they do not establish a new mechanism by themselves.

   **Fix:** Use the already planned matched predictor comparison, paired nuisance analysis, and unweighted-LoRA control to identify the distinctive result. Report scoring cost alongside discrimination. If the result supports only preliminary encoder-score association, retain that conclusion rather than presenting the full reward contribution as established. No additional benchmark suite or model stack is needed.

**Simplification Opportunities**

- Restrict B4 to the smallest setting with reliable background recovery; this avoids introducing an inpainting pipeline.
- Use one explicit visibility-state interface for endpoint evaluation and B4 eligibility, while preserving the distinction between detections and predicted tracks.

**Modernization Opportunities: NONE.** The chosen primitives are appropriate. Adding another foundation-model component would not fix the statistical or integration issues above.

**Drift Warning: NONE at the problem level.** The narrower persistence endpoint and reduced Main subset must remain explicit limits on the conclusions. Reporting blocked or unresolved downstream stages preserves the question but leaves its reward portion unanswered.

**Final-round verdict: REVISE.** The maximum refinement round does not change the READY threshold. Preserve **M0=B1, M1=B2, M2=B3 conditional on M1=yes, and M3=B4**. This review verified CPU logic and sampling; no GPU experiments were run.
</details>
