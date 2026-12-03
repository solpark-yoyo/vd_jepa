# Round 2 Refinement

## Problem Anchor
(unchanged) Can a frozen V-JEPA 2 quantity serve as a physical-plausibility signal — first as a detector (B1→B2), then, only if yes, as a LoRA reward (B3) and its contrastive form (B4)? Frozen V-JEPA 2 ViT-L, IntPhys 2 evaluation-only, 1× H100, ≤ 48 GPU-h, offline. M0 = B1, M1 = B2, M2 = B3 (only if M1 = yes), M3 = B4.

## Anchor Check
Preserved (reviewer round 2). Claims are narrowed explicitly (below), not drifted.

## Simplicity Check
B3 and B4 share one object-track interface, one candidate cache, one scorer, one trainer. No new modules for B1/B2.

## Changes Made

### 1. Complete quartets enforced exactly (CRITICAL) — implemented
`b2_compare.py` now requires the four identities {1,2} × {Possible, Impossible}, each with a finite score. Regression test: every scene missing pair 2 → 0 eligible scenes, verdict "no" (`test_no_complete_quartet_is_no`). 7 unit tests pass.

### 2. Budget subset is condition-stratified, fixed seed, selected before scoring (CRITICAL) — implemented
`b1_list.py --n_scenes N --seed S` (shell: `N_SCENES=N SCENE_SEED=S bash shells/run_B1.sh`) draws N complete scenes stratified by condition (largest-remainder quotas, order sha256(seed:scene)). A reduced run is labelled "Main subset (N scenes, seed S)". `LIMIT_SCENES` (metadata prefix) is kept only for the pilot.

### 3. Total budget (CRITICAL)
| item | GPU-h | when fixed |
|---|---|---|
| M0 pilot (Debug, 8 clips) | measured | before Main |
| M0 B1 Main or stratified subset | ≤ 20 | after pilot (N from s16) |
| M1 B2 | 0 (CPU) | – |
| M2 B3: candidate generation + candidate scoring + weighted LoRA + unweighted-LoRA control + evaluation | ≤ 18 | at M2 design (next meeting), from measured generation/scoring cost |
| M3 B4: negative construction + negative scoring + LoRA + evaluation | ≤ 5 | at M3 design |
| stopping margin | 5 | – |
Each stage stops when its line is exhausted; a stage that cannot fit is reported as not run, not shrunk silently.

### 4. Coverage wording (IMPORTANT)
The coverage numbers are **estimated divergence onset inside the sampled window** (full-frame grayscale proxy), not verified visibility. Debug: 19/30 estimated inside, 4 after, 7 unknown (no clear divergence). Before Main, the pilot exports the exact 16 cropped model-input frames of the Debug pairs (existing `utils_local/jepa_score/topk_video.py --ns 4 --sheet_frames 16` on the 8 pilot clips draws exactly the frames the model saw, after crop) and a human checks a handful. A negative Main result is reported as a result about this observation configuration (T = 16, 4 fps, center window, 256² crop).

### 5. B3 endpoint and pre-check (CRITICAL) — design, fixed before M2 starts
- Endpoint (pre-registered form): on a held-out set of controlled prompts ("a <object> moves behind <occluder> and reappears", "a <object> falls onto <surface>", …), an object-persistence failure = the prompted object is missing in any sampled frame after its first appearance while not occluded, or the requested motion is absent. Aggregate = failure rate with a prompt-bootstrap CI.
- Evaluator: an open-vocabulary detector + tracker available offline is required; which one is a user decision at the next meeting (none is in the offline image yet). **If none is available offline, M2 is not started** and B3 is reported as blocked by the endpoint, not as negative.
- Pre-check before any fine-tuning: on a predefined 10 % slice of the candidate cache, the reward ordering must agree with the endpoint (Spearman between reward and endpoint success > 0, bootstrap CI excluding 0). Otherwise report "reward does not transfer to generated video" and stop M2.
- Fixed at design time: generator (Wan2.2-TI2V-5B candidate), J candidates per prompt, τ, LoRA rank/targets, steps, clip format — chosen so the budget line above holds. Within-prompt weighting removes cross-prompt offsets only; motion/appearance confounds among candidates are measured by the paired pixel statistics as in B2.

### 6. B4 eligibility and compositing control (CRITICAL) — design
- Eligible positive: the same tracker gives a continuous valid track of the object over the whole clip, object inside the frame and unoccluded at the intervention frame t.
- Negative: object region replaced by the clip's own background (temporal median of the object-free frames) from t onward.
- Compositing control: the same replacement applied but the object pasted back (no physical change) → its score margin must be within noise; otherwise artifacts drive the margin and M3 is reported unresolved.
- B3-vs-B4 comparison uses the **same eligible candidates** for both.

### 7. Reference method on the positive path (IMPORTANT)
If B2 = yes, a matched predictor-surprise comparison (V-JEPA 2 predictor on the same frames) is required before any paper-level claim; it needs the predictor weights and code offline (not present in the pure-torch copy). Until then the conclusion of this round is limited to: "preliminary evidence about an encoder-only score".

## Revised Proposal (deltas only)
- B1: pilot → stratified Main subset if needed; coverage + contact-sheet audit.
- B2: decision unchanged (p < 0.05 ∧ |AUROC − 0.5| ≥ 0.1 ∧ direction agreement), on exact complete quartets.
- B3/B4: designs above; M2 needs an offline evaluator and passes the reward-transfer pre-check.
