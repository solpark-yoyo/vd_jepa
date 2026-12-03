# Research Proposal: JEPA-SCORE as a physical-plausibility reward for video generation (meeting 261105, topic B)

## Problem Anchor
- **Bottom-line problem**: Can a quantity computed from a frozen video world model (V-JEPA 2) serve as a *physical plausibility* signal — first as a detector that separates physically possible from impossible videos, then as a reward that improves generated videos when used for LoRA fine-tuning? (meeting note N09: "reward model 설계: physical plausibility 를 videojepa quantity 로 설계할 수 있을까?")
- **Must-solve bottleneck**: Video generators violate object permanence, solidity, continuity and shape constancy; existing rewards (aesthetic, CLIP alignment, optical-flow smoothness) do not measure these. A reward must first *rank* plausible above implausible content before it is worth optimizing.
- **Non-goals**: training a new physics model or a new JEPA; a human-rating study; a new benchmark; beating video-generation SOTA in this round.
- **Constraints**: 1× H100 80GB per idea, ≤ 48 GPU-h, offline air-gapped server (no internet, no pip); frozen V-JEPA 2 ViT-L (`vjepa2-vitl-fpc64-256`, already on the server); IntPhys 2 (CC BY-NC 4.0, evaluation only → may not be used to train the generator).
- **Success condition**: (B2) on IntPhys 2 Main, within-scene Possible vs Impossible JEPA-SCORE differs consistently (scene sign test p < 0.05 and |AUROC − 0.5| ≥ 0.1). Only if yes: (B3) LoRA fine-tuning with this reward improves an independent plausibility measure; (B4) a contrastive (+/−) form improves more than the single score.

## Technical Gap
1. Current failure point: generators are trained/evaluated with rewards that are blind to intuitive-physics violations.
2. Why naive fixes fail: VLM judges are expensive, not differentiable, and weak at short-horizon physics; pixel-level flow consistency rewards smoothness, not permanence or solidity.
3. Smallest adequate intervention: reuse a frozen self-supervised video encoder trained to predict in representation space (V-JEPA 2) and read out a scalar from it without training.
4. Frontier-native alternative: V-JEPA 2 *predictor surprise* (prediction error of masked/future tokens, as in "intuitive physics from self-supervised pretraining", arXiv 2502.11831) — known to detect IntPhys violations. JEPA-SCORE (arXiv 2510.05949) is an encoder-only density-like score (Σ log singular values of the input Jacobian of the mean embedding) never tested on physics.
5. Core technical claim: JEPA-SCORE of a frozen V-JEPA 2 encoder, measured on the same frames, separates physically possible from impossible videos of the same scene.
6. Required evidence: within-scene paired comparison on IntPhys 2 (controls appearance), a cheap nuisance check, and only then a reward use.

## Method Thesis
A frozen V-JEPA 2 ViT-L encoder's JEPA-SCORE (score(x) = Σ_k log max(σ_k(∂f/∂x), 1e-6), f = mean of last-LayerNorm patch tokens, K = 1,024) is an encoder-only physical-plausibility quantity: within the same scene it is consistently different for Possible and Impossible videos, and the sign of that difference defines a reward.

## Contribution Focus
- Dominant: testing (and, if positive, using) an encoder-only JEPA quantity as a physics reward signal — measured, not trained.
- Supporting (conditional): LoRA reward fine-tuning with this signal (B3), and its contrastive form (B4).
- Explicitly excluded: new training of V-JEPA, VLM judges, multi-reward mixtures.

## Proposed Method
### Complexity Budget
- Frozen / reused: V-JEPA 2 ViT-L weights, pure-torch encoder + preprocessing (`utils_local/jepa_score`, v1.4, bit-identical to the official HF classes), IntPhys 2 metadata.
- New: a list builder (IntPhys 2 → video, label, scene) and a within-scene comparison (sign test + AUROC). B3/B4 reward code only after B2 = yes.
- Excluded on purpose: window search, multi-model ensembles, learned heads on embeddings.

### System Overview
IntPhys 2 Main (1,012 videos = 253 scenes × {1_Possible, 1_Impossible, 2_Possible, 2_Impossible}, 512², 60 fps, ~10.6 s) → frame sampling (T = 16, 4 fps → native stride 15, center window ≈ 4 s) → 256² center crop → V-JEPA 2 encoder → mean token f → exact Jacobian J = ∂f/∂x (1,024 × 16·3·256²) → singular values → score per video → within-scene d = mean(Possible) − mean(Impossible) → sign test, AUROC.

### Core Mechanism
- Input: one clip x ∈ R^{16×3×256×256}; Output: scalar score. Exact Jacobian via K vectorized backward passes (chunked), singular values from float64 eigvalsh(JJᵀ).
- Readout is fixed in advance; the direction (whether Possible scores higher) is *not* fixed in advance; B2 reports it and B3 uses it.

### Optional Supporting Component (B3/B4, conditional on B2 = yes)
- B3 reward-weighted LoRA: sample clips from a frozen generator (candidate: Wan2.2-TI2V-5B, available locally), score them with sign-corrected JEPA-SCORE, fine-tune LoRA on the top-weighted samples (no gradient through the score; reward-weighted regression). Training prompts are not IntPhys 2 (license).
- B4 contrastive: positive = generated clip, negative = the same clip with time structure broken (reverse / shuffle), reward = margin score(+) − score(−).

### Modern Primitive Usage
V-JEPA 2 is used as a frozen critic (reward model), not trained.

### Integration into Downstream Pipeline
The score is a drop-in scalar reward for any video generator's LoRA fine-tuning loop.

### Training Plan
B1/B2: none. B3/B4: designed after B2; budget separate.

### Failure Modes and Diagnostics
- Violation outside the 4 s center window → score cannot see it. Diagnostic: check per-condition sign rates; if B2 = no, inspect where events happen in Debug videos before concluding.
- Score tracks complexity/motion, not physics. Diagnostic: within-scene pairing keeps appearance nearly fixed; report Spearman of score with frame-difference and PNG bpp (already logged per video).
- One structural zero singular value (last LayerNorm) adds a constant; does not change ranking.

### Novelty and Elegance Argument
JEPA-SCORE has only been reported on images; predictor surprise has been used for physics. Testing whether the encoder alone (no predictor, no training) carries the physics signal is a minimal, falsifiable question that directly decides whether a cheap reward is possible.

## Claim-Driven Validation Sketch
### Claim 1 (B1→B2): within-scene separation
- Baseline: chance (AUROC 0.5, sign test).
- Metric: scene sign-test p, video AUROC, per-condition sign rate.
- Expected: consistent direction in ≥ 60 % of scenes.
### Claim 2 (B3, conditional): reward fine-tuning improves plausibility
- Baseline: the frozen generator. Metric: an independent plausibility measure (open question; must not be JEPA-SCORE itself).

## Experiment Handoff Inputs
- Milestones fixed by the meeting TODO list: M0 = B1 (measure), M1 = B2 (compare), M2 = B3 (only if M1 = yes), M3 = B4.
- Shells: `shells/run_B1.sh` … `run_B4.sh`.

## Compute & Timeline Estimate
- M0: 1,012 × s16 (s16 = seconds per clip at T = 16 on H100, unmeasured; exact Jacobian needs 1,024 backward passes). M1: CPU seconds. M2/M3: separate.
