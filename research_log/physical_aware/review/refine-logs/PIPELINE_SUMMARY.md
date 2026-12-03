# Pipeline Summary (/research-refine-pipeline)
1. `/research-refine` with Codex gpt-6-astra xhigh, 3 rounds → `FINAL_PROPOSAL.md` (6.95/10, REVISE).
2. `/experiment-plan` → `EXPERIMENT_PLAN.md` updated from the final proposal (milestones and shells unchanged: M0 = B1 `run_B1.sh`, M1 = B2 `run_B2.sh`, M2 = B3 `run_B3.sh` only if M1 = yes, M3 = B4 `run_B4.sh`).
Next: code review (experiment-bridge Phase 2.5) → smoke in the reused H100 image → bundle.
