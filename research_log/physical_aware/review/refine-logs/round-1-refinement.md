# Round 1 Refinement

## Problem Anchor
(unchanged, copied from round 0) Can a quantity from a frozen V-JEPA 2 serve as a physical-plausibility signal — first as a detector separating physically possible from impossible videos (B1→B2), then, only if yes, as a LoRA reward (B3) and its contrastive form (B4)? Constraints: frozen V-JEPA 2 ViT-L, IntPhys 2 evaluation-only, 1× H100, ≤ 48 GPU-h, offline. Milestones fixed by the meeting: M0 = B1, M1 = B2, M2 = B3 (only if M1 = yes), M3 = B4.

## Anchor Check
B1/B2 remain the anchored core. B4's reverse/shuffle pairs were drift (temporal corruption ≠ physical violation) → replaced by one explicit physical intervention with an eligibility rule. No other drift.

## Simplicity Check
Dominant contribution narrowed to one falsifiable question: **does the encoder's Jacobian volume carry physics information without the predictor?** B3/B4 share one candidate cache, one scorer, one trainer; only the weights differ.

## Changes Made

### 1. B2 decision rule (Validation Focus, CRITICAL) — implemented
- `b2_compare.py` now requires **agreement of direction** between the scene sign test and the pooled AUROC, in addition to p < 0.05 and |AUROC − 0.5| ≥ 0.1. The reviewer's counter-example (63/100 positive scenes, p = 0.012, AUROC 0.397) now returns "아니오" (unit test `test_direction_disagreement_is_no`).
- Primary analysis only on **complete quartets** with finite scores (Main: 253 scenes × 4).
- Adds within-pair ranking accuracy P(score(Possible) > score(Impossible)) per (scene, pair) with a **scene-bootstrap 95 % CI**.
- The selected direction is written as `reward_sign` and is **frozen** before any downstream use.
- Auxiliary (not part of the decision): the same paired sign analysis on the already logged pixel statistics (frame_diff, png_bpp, grad_mag, luma); per-condition sign rates.

### 2. Event visibility checked before Main (Validation Focus) — implemented
- New `b1_coverage.py` (CPU, run inside `run_B1.sh` before scoring): for each (scene, pair), the Possible and Impossible renders share the scene until the violation, so the first frame where their per-frame difference rises clearly above its first-second baseline is a proxy for the violation time. It records whether that frame falls inside the sampled window (T = 16, 4 fps, center).
- Debug (60 videos, 30 pairs), measured 2026-11-14: violation inside the window 19, after it 4, before 0, no clear divergence 7. B2 reports ranking accuracy on in-window pairs as a pre-registered secondary; the primary decision stays on all complete quartets (no post-hoc subsetting).

### 3. Compute budget (Feasibility, CRITICAL)
- M0 starts with a capped pilot: `SPLIT=Debug LIMIT_SCENES=2` (8 clips) → measured s16 and peak VRAM from `timing.csv`.
- One budget for the idea: t_B1 + t_B3 + t_B4 ≤ 48 GPU-h. Rule (pre-registered): if 1,012 × s16 > 24 GPU-h (half the cap), M0 measures the first N complete scenes in metadata order with N = floor(24 h × 3600 / (4 × s16)); scenes are kept whole (quartets; set with `LIMIT_SCENES=N bash shells/run_B1.sh`, the operator reads s16 from the pilot's `timing.csv`). The remainder of the cap is reserved for M2/M3.
- Scores are cached; B2 is CPU only.

### 4. B3 recipe made concrete (Method Specificity, CRITICAL) — design only, executed only if M1 = yes
- Prompts: non-IntPhys prompts with objects in motion (held-out controlled prompt set for evaluation, disjoint from training prompts).
- For each training prompt p, generate J candidates x_pj from the frozen generator (cached), score r_pj = reward_sign · S(x_pj), weights w_pj = softmax_j(r_pj / τ) **within prompt** (removes cross-prompt complexity differences), loss = Σ_p Σ_j w_pj · L_gen(x_pj, p; θ_LoRA) with the generator's native objective, weights detached.
- Control: **unweighted LoRA on the same candidate cache** with matched updates, plus the frozen generator.
- Endpoint fixed before training: object-persistence violations on held-out controlled prompts (missing object or failure to perform the requested motion counted as failure). Evaluator and its offline availability remain an open question (user decision); JEPA-SCORE itself is not the endpoint.
- Hyperparameters (J, τ, LoRA rank/targets, steps, clip format) are left to the M2 design with the user; budget comes from the remainder of the 48 GPU-h.

### 5. B4 pairs (Problem Fidelity, CRITICAL) — design only
- Positive x⁺ = an eligible generated clip (object fully visible in the first and last sampled frames, checked automatically); negative x⁻ = the same clip with **one explicit violation**: the tracked object region replaced by background from frame t onward (object disappearance while visible). r = reward_sign · [S(x⁺) − S(x⁻)]. Same cache/trainer as B3.
- If eligible pairs cannot be constructed reliably, M3 is reported as unresolved rather than substituting temporal-order corruption.

### 6. Contribution framing (Contribution Quality)
- Predictor surprise (V-JEPA prediction error, arXiv 2502.11831 — studied on V-JEPA, not this exact V-JEPA 2 ViT-L / IntPhys 2 setup) is named as the reference method. It is **not implemented in this round** (the pure-torch V-JEPA 2 copy has no predictor); it is listed as the first follow-up if B2 = no, to tell whether the failure is encoder-only.
- The structural-zero claim is qualified: the saved spectra (`sv/<id>.npy`) are re-scored without the smallest singular value (`analyze.py` floor diagnostic) to confirm ranking stability.

## Revised Proposal (deltas only; everything else as round 0)
- B1: + coverage step; + pilot and budget rule.
- B2: decision = p < 0.05 ∧ |AUROC − 0.5| ≥ 0.1 ∧ direction agreement; reports pair accuracy + CI, in-window secondary, paired nuisance, per-condition.
- B3/B4: recipes above; unimplemented until M1 = yes.
