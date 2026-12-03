# Review Summary — topic B (meeting 261105)
**Rounds**: 3 / 3 (max set for this run; skill default 5) · **Final**: 6.95/10, REVISE (READY needs ≥ 9)

## Problem Anchor
Frozen V-JEPA 2 quantity as a physical-plausibility signal: detector first (B1→B2), reward only if yes (B3, B4). M0 = B1, M1 = B2, M2 = B3 (M1 yes), M3 = B4.

## Round-by-round resolution
| Round | Main criticisms | What changed |
|---|---|---|
| 1 (5.75) | B2 gate accepts contradictory directions; event visibility checked too late; 48 GPU-h not reconciled (B1 alone could use it); B3 objective undefined; B4 reverse/shuffle ≠ physical violation | direction-agreement rule + quartets + pair accuracy CI (code); `b1_coverage.py` (code); pilot + budget rule; within-prompt softmax reward-weighted LoRA + unweighted control; B4 = object disappearance |
| 2 (6.75) | quartet filter inferred from data (2-video scenes counted complete); metadata-prefix subset biased (64 % solidity); B3 endpoint not executable; B4 eligibility/artifacts; predictor reference only on failure path | exact quartets + regression test (code); stratified fixed-seed subset (code); full budget table; endpoint + evaluator gate + transfer pre-check; continuous-track eligibility + compositing control; predictor surprise required before claims |
| 3 (6.95) | pooled transfer check can accept wrong within-prompt order; evaluator states (occluded/absent/missed) undefined; B4 control could be identity; budget omitted pilot/reference and B1 had no runtime cap | folded into FINAL_PROPOSAL: within-prompt ranking transfer check with ≥ 20 prompts and inconclusive band; observed/occluded/absent/missed interface; non-identity control + fixed-camera eligibility; budget with pilot 1 + reference 4 GPU-h; `B1_MAX_HOURS` cap (code) |

## Remaining (why not READY)
- B3/B4 depend on an offline object detector/tracker that does not exist on the offline server yet (user decision).
- Predictor-surprise reference needs the V-JEPA 2 predictor offline.
- Contribution is an empirical hypothesis about an existing score; novelty rests on the result.
