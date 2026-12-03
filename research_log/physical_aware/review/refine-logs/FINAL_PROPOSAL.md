# Final Proposal — JEPA-SCORE as a physical-plausibility signal (meeting 261105, topic B)

Refinement: `/research-refine-pipeline` (this skill's `/research-refine` with Codex gpt-6-astra xhigh as reviewer, 3 rounds = max set for this run).
Final score 6.95/10, verdict **REVISE** (not READY). B1/B2 are judged a credible detector pilot; B3/B4 remain designs with
explicit gates (evaluator availability, transfer check, budget). Round-3 items are folded in below (marked R3).

## Problem Anchor
- **Bottom-line problem**: Can a frozen V-JEPA 2 quantity serve as a physical-plausibility signal — first a detector separating physically possible from impossible videos (B1→B2), then, only if yes, a LoRA reward (B3) and its contrastive form (B4)?
- **Must-solve bottleneck**: generator rewards are blind to intuitive-physics violations; a reward must first rank plausible above implausible content.
- **Non-goals**: training V-JEPA or a physics model; human ratings; a new benchmark; SOTA generation.
- **Constraints**: frozen V-JEPA 2 ViT-L (`vjepa2-vitl-fpc64-256`); IntPhys 2 evaluation-only (CC BY-NC 4.0); 1× H100 80GB; ≤ 48 GPU-h; offline (no internet, no pip).
- **Success condition**: B2 = yes on IntPhys 2 Main (see decision rule). B3/B4 claims only after their gates pass.
- **Milestones (fixed by the meeting)**: M0 = B1, M1 = B2, M2 = B3 (only if M1 = yes), M3 = B4.

## Method Thesis
Within the same IntPhys 2 scene, the JEPA-SCORE of a frozen V-JEPA 2 encoder (score = Σ_k log max(σ_k(∂f/∂x), 1e-6), f = mean last-LayerNorm patch token, K = 1,024; T = 16, 4 fps, center window, 256² crop) differs consistently between Possible and Impossible videos; the sign of that difference, frozen at M1, defines a reward.

## Dominant contribution and its limits
One falsifiable question: does the encoder's Jacobian volume carry physics information **without the predictor**? If B2 = yes, a matched predictor-surprise comparison (V-JEPA 2 predictor on the same frames, cost reported) is required before any paper-level claim; it needs predictor weights/code offline (not in the current copy). Without it, the conclusion is limited to "preliminary evidence about an encoder-only score".

## B1 (M0) — measurement (implemented)
- IntPhys 2 Main: 1,012 videos = 253 scenes × {1,2}_{Possible, Impossible} (verified 2026-11-14), 512², 60 fps, 635–938 frames (61 pairs of unequal length; coverage uses both windows). Sampling = the reused official rule: clip length 16 × 15 = 240 native frames, 16 frames by linspace inside it (gaps 15–16).
- Order: Debug pilot (`SPLIT=Debug LIMIT_SCENES=2`, 8 clips) → s16, peak VRAM; contact sheet of the exact cropped model frames (`topk_video.py --ns 4 --sheet_frames 16`) for a human visibility audit → Main, or a **condition-stratified fixed-seed subset** (`N_SCENES`, `SCENE_SEED`) chosen before scoring if the budget requires; a subset is labelled as such.
- Coverage proxy (`b1_coverage.py`, CPU): estimated divergence onset of each Possible/Impossible pair vs the sampled window. Debug: 19/30 estimated inside, 4 after, 7 unknown. It is a proxy, not verified visibility.
- Runtime cap: `B1_MAX_HOURS` (default 18; R3) — the shell stops scoring with TERM and records "중단" with counts; rerun resumes.

## B2 (M1) — decision (implemented)
- Only complete quartets (all four identities with finite scores).
- Yes ⇔ scene sign test p < 0.05 **and** |AUROC − 0.5| ≥ 0.1 **and** the two directions agree. `reward_sign` is frozen at this point. [가정: thresholds to be confirmed by the user before M1.]
- Reported: pair ranking accuracy + scene-bootstrap 95 % CI; secondary (pre-registered, not in the decision): in-window pairs, per-condition sign rates, the same paired analysis on pixel statistics (frame_diff, png_bpp, grad_mag, luma); floor diagnostic on saved spectra.
- A "no" is a result about this observation configuration (T = 16, 4 fps, center window, 256² crop).

## B3 (M2, only if M1 = yes) — design, not implemented
- Cache: generator (candidate Wan2.2-TI2V-5B), held-in training prompts (non-IntPhys), J candidates per prompt; reward r = reward_sign · S(x).
- Objective: L = Σ_p Σ_j softmax_j(r_pj / τ) · L_gen(x_pj, p; θ_LoRA), weights detached. Control: unweighted LoRA on the same cache, matched updates; plus the frozen generator.
- **Endpoint interface (R3)**: an offline detector + tracker with explicit per-frame states *observed / occluded / absent / missed* (observed detections kept separate from tracker predictions, confidence threshold fixed), and a motion criterion; validated on a small set of known persistent, disappearing, occluded and motionless clips before use. Aggregate = persistence-failure rate on held-out controlled prompts with a prompt-bootstrap CI. It measures persistence only (not solidity or collision dynamics). **If no evaluator exists offline, M2 is reported as blocked.**
- **Transfer check (R3)**: on a predefined slice of complete candidate groups, within-prompt success-vs-failure ranking accuracy of the reward, averaged over ≥ 20 informative prompts, prompt-bootstrap CI; above chance → proceed; below → stop ("reward does not transfer"); CI spanning chance → inconclusive (report, user decides).

## B4 (M3) — design, not implemented
- Eligibility (R3): fixed-camera clips with a continuous observed object track, object unoccluded at the intervention frame t, and enough object-free observations of the affected pixels to fill them.
- Negative: object pixels filled with the clip's own background from t onward. **Control (R3)**: the same mask/fill applied to a matched background region while the object keeps its trajectory (non-identity edit); its margin must stay within a pre-set bound, else M3 unresolved.
- r = reward_sign · [S(x⁺) − S(x⁻)]; B3 vs B4 compared on the **same eligible candidates** (B3 rerun on them if needed).

## Budget (≤ 48 GPU-h, R3)
| line | GPU-h |
|---|---|
| pilot (Debug 8 clips + contact sheet) | 1 |
| predictor-surprise reference (if B2 = yes and assets exist) | 4 |
| B1 Main / stratified subset (`B1_MAX_HOURS`) | ≤ 18 |
| B3 generation + scoring + weighted LoRA + control + evaluation (+ rerun on B4-eligible set) | ≤ 15 |
| B4 negatives + scoring + LoRA + evaluation | ≤ 5 |
| reserve | 5 |
Pilot and reference are deducted before choosing the B1 subset and the cache size. A stage that cannot fit is reported as not run.
