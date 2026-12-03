# Round 1 Review (Codex gpt-6-astra, xhigh, threadId 01a1d8ff-da14-7b41-bdcf-f2969c944151)

- Overall 5.75/10, verdict REVISE
- Scores: Problem Fidelity 6, Method Specificity 6, Contribution Quality 5, Frontier Leverage 8, Feasibility 4, Validation Focus 5, Venue Readiness 5

<details><summary>raw response</summary>

**Verdict: REVISE. Overall score: 5.75/10.**

The proposal poses a useful, focused question and makes B1/B2 largely implementable. Its main weaknesses are the validity of the contrastive pairs, an inconsistent reward-direction gate, unspecified downstream evaluation, and an unverified compute budget.

**Calibration: none.** No curated three-good/three-bad exemplar set was available in the supplied bundle or repository locations checked. No nearest reference anchor can therefore be assigned.

**GAP:** The proposal is substantially stronger as a detector pilot than as a method for improving generated-video physics. Closing that gap requires a concrete reward-training recipe and evidence that its gains concern physical violations rather than temporal corruption or ordinary self-training.

| Dimension | Score | Weight |
|---|---:|---:|
| Problem Fidelity | 6/10 | 15% |
| Method Specificity | 6/10 | 25% |
| Contribution Quality | 5/10 | 25% |
| Frontier Leverage | 8/10 | 15% |
| Feasibility | 4/10 | 10% |
| Validation Focus | 5/10 | 5% |
| Venue Readiness | 5/10 | 5% |

Weighted total: \(0.15(6)+0.25(6)+0.25(5)+0.15(8)+0.10(4)+0.05(5)+0.05(5)=5.75\).

**1. Problem Fidelity — 6/10. Priority: CRITICAL.**

B1/B2 directly address the anchor. B4 introduces local drift: an arbitrary generated clip is not necessarily physically plausible, reversal does not necessarily violate the targeted physical laws, and shuffling can expose editing artifacts without establishing sensitivity to permanence, solidity, or shape constancy.

**Concrete fix:** Define what makes each B4 positive physically valid and each negative invalid. Use one explicit violation intervention on eligible, non-IntPhys clips—for example, an object disappearance while fully visible—with an eligibility check and matched preprocessing. Apply the B2-selected sign consistently:
\[
r_{\mathrm{contrast}}=s\,[S(x^+)-S(x^-)].
\]
If valid pairs cannot be constructed, leave M3 unresolved rather than interpreting temporal-order discrimination as successful physical contrast. IntPhys remains evaluation-only.

**2. Method Specificity — 6/10. Priority: CRITICAL.**

The detector’s representation, Jacobian, and numerical computation are specified. B3’s “top-weighted samples” leaves the actual learning objective undefined, while B4 lacks a reliable pair-construction interface.

**Concrete fix:** Commit to one cached, offline reward-weighted fine-tuning recipe. For prompt \(p\), generate multiple candidates \(x_{pj}\), compute \(r_{pj}=sS(x_{pj})\), and use:
\[
w_{pj}=\operatorname{softmax}_{j}(r_{pj}/\tau),\qquad
\mathcal L=\mathbb E_p\sum_jw_{pj}\,
\mathcal L_{\mathrm{generator}}(x_{pj},p;\theta_{\mathrm{LoRA}}).
\]
Use the selected generator’s native training objective and detach the weights. Specify reward scaling, temperature, candidates per prompt, LoRA targets/rank, training steps, clip format, and checkpoint. Within-prompt weighting matters because cross-prompt score differences can reflect scene complexity.

Design this interface now; execute M2 only after M1 succeeds.

**3. Contribution Quality — 5/10. Priority: IMPORTANT.**

The proposal is parsimonious, but its novelty currently rests on applying an existing score to another domain. Local encoder sensitivity is not automatically physical plausibility, and the density interpretation does not establish that connection. The original JEPA-SCORE result depends on its training assumptions and defines the theoretical score over the Jacobian’s nonzero singular values. [JEPA-SCORE paper](https://arxiv.org/html/2510.05949v1)

**Concrete fix:** Center the contribution on one falsifiable distinction: **does encoder Jacobian volume provide useful physics information without the predictor?** Include frozen predictor surprise as the one substantive reference method, using matched observations and reporting scoring cost. Keep B3/B4 as applications of this mechanism.

Also qualify the structural-zero assertion: its contribution is constant only when numerical computation reliably floors that direction. Reuse the existing [spectral-floor diagnostic](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/jepa_score/analyze.py:329) to check ranking stability from saved spectra.

**4. Frontier Leverage — 8/10.**

Frozen V-JEPA 2, representation-based scoring, and gradient-free reward-weighted adaptation are appropriate primitives. Additional LLM/VLM/RL modules are not justified.

Correct the literature attribution: arXiv:2502.11831 studies **V-JEPA**, including IntPhys, GRASP, and InfLevel; it does not by itself establish the performance of this exact V-JEPA 2 ViT-L configuration on IntPhys 2. Its prediction-error approach is nevertheless the natural reference. [Intuitive-physics paper](https://arxiv.org/html/2502.11831v1)

The “VLMs are not differentiable” objection is also immaterial to the proposed B3 recipe, which does not differentiate through its reward.

**5. Feasibility — 4/10. Priority: CRITICAL.**

The 48 GPU-hour limit is not reconciled with the complete method. Calling B3/B4 budgets “separate” conflicts with the stated per-idea cap.

At the specified shape, each float32 Jacobian occupies **12 GiB**. The implementation stores large Jacobians in CPU RAM and transfers blocks for Gram computation; GPU capacity alone therefore does not establish feasibility. [Scoring implementation](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/jepa_score/vjepa2_score.py:120)

For 1,012 videos, **170.75 seconds per clip consumes all 48 hours on B1 alone**.

**Concrete fix:** Begin M0 with a capped timing/memory pilot, then enforce one budget:
\[
t_{\mathrm{B1}}+t_{\mathrm{reference}}+t_{\mathrm{generation}}
+t_{\mathrm{reward\ scoring}}+t_{\mathrm{B3/B4}}+t_{\mathrm{evaluation}}
\le48\text{ GPU-h}.
\]
Account for additional B4 negative scores. Cache scores once. Verify generator, predictor, training code, and dependencies are present in the offline image before committing to their use. “Encoder-only” and “no training” should not imply “cheap” until measured.

**6. Validation Focus — 5/10. Priority: CRITICAL.**

The experiments are compact, but several omissions prevent a trustworthy decision:

- **Reward direction can be contradictory.** The [B2 gate](/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b2_compare.py:36) accepts a significant two-sided sign test and an absolute pooled-AUROC gap without requiring agreement. Using its actual functions, a synthetic example with 63/100 positive scene differences gives \(p=0.0120\) and AUROC \(=0.3969\), yet passes. The two statistics imply opposite reward orientations.
- **Event visibility is checked too late.** Inspecting temporal coverage only after failure makes the interpretation depend on the result. Spatial cropping and 4-fps sampling can also remove relevant evidence.
- **Nuisance correlations are insufficient.** A weak global Spearman correlation does not establish physics specificity, and a strong correlation need not invalidate a useful signal.

**Concrete fix:** Preserve the stipulated p-value/AUROC thresholds, additionally require a common reward direction, and report within-scene ranking accuracy with scene-level uncertainty. Require finite scores and complete quartets; the local metadata does contain exactly 253 four-video scenes. A two-sided discovery test is legitimate, but freeze the selected direction before downstream evaluation.

Check sampled event visibility on Debug before Main, then freeze preprocessing. Compare the already logged frame-difference and PNG-complexity quantities using the same paired analysis. These checks require little additional computation.

**7. Venue Readiness — 5/10. Priority: IMPORTANT.**

Even a successful B2 result would establish a promising association. The current B3 comparison cannot attribute improvement specifically to the reward, and its independent plausibility endpoint remains undefined.

**Concrete fix:** Compare reward-weighted LoRA against **unweighted LoRA on the same candidate cache**, with matched updates, alongside the frozen generator. Fix an independent endpoint before training—for example, object-persistence violations on held-out controlled prompts, with missing objects and failure to perform the requested motion counted as failures. Specify the evaluator’s implementation and offline availability.

Such a restricted endpoint supports a claim about the tested property; it cannot establish improvement across all four physics categories. Keep B4 as a matched comparison using the same training pipeline.

**Simplification Opportunities**

1. Reuse one candidate cache, scorer, and LoRA trainer for B3/B4; change only the reward construction and weights.
2. Replace the reverse/shuffle menu with one justified physical intervention and explicit eligibility criteria.
3. Reuse existing nuisance statistics and saved-spectrum diagnostics instead of adding learned diagnostic modules.

**Modernization Opportunities: NONE.** The architecture is already modern enough. Predictor surprise is a necessary reference; replacing JEPA-SCORE with it would change the encoder-only research hypothesis and should be declared explicitly.

**Drift Warning:** B4 currently substitutes generated-versus-temporally-corrupted discrimination for verified physically plausible-versus-implausible contrast. B1/B2 remain anchored. Ending after B2 would leave the conditional reward-improvement objective unfulfilled.

**Verdict: REVISE.** Preserve **M0=B1, M1=B2, M2=B3 conditional on M1=yes, and M3=B4**. This review used proposal/code inspection, a local metadata audit, and a synthetic statistical check; no GPU experiments were run.
</details>
