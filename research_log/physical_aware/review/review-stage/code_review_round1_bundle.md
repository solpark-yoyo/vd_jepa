# Code review bundle — round 1 (experiment-bridge Phase 2.5)

Review the following experiment implementation for correctness. Read the files yourself (read-only).

## Experiment Plan
/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/EXPERIMENT_PLAN.md (milestones M0 = B1, M1 = B2; B3/B4 not implemented and exit 4 by design)
plus the final refined proposal: /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/FINAL_PROPOSAL.md (the B1/B2 parts are implemented in code; B3/B4 are designs only).

## Method Description
/home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/refine-logs/round-0-initial-proposal.md (Problem Anchor, Method Thesis, System Overview)

## Implementation (scope of this review)
- Shells (one TODO = one shell, run by a human without agents on an offline H100 inside image aris-ps-run_20261114_jepa:h100, python 3.10, torch 2.9.0): /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/RUN.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/_todo_common.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/_js.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B1.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B2.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B3.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/run_B4.sh, /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/shells/README.md
- TODO code: /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/todo261105/b1_list.py, b1_coverage.py, b2_compare.py, tests/test_todo261105.py
- JEPA-SCORE measurement (reused v1.4, already reviewed elsewhere; check only how B1 calls it and whether the IntPhys 2 case breaks an assumption): /home/geonsoo/Desktop/Datasets/Parksol/vd/aris_harness/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01/utils_local/jepa_score/measure.py, videos.py, vjepa2_score.py
- Data facts: IntPhys 2 Main metadata = /home/geonsoo/Desktop/Datasets/Parksol/vd/ori_vd_0/datasets/IntPhys2/Main/metadata.csv (1,012 rows, 253 scenes x 4 types, 512x512, 60 fps, 636 frames), Debug = same folder /Debug (60 rows).

Check for:
1. Does the code correctly implement the method described in the proposal?
2. Are all hyperparameters from the plan reflected in the code?
3. Are there any logic bugs (wrong loss function, incorrect data split, missing eval)?
4. Is the evaluation metric computed correctly?
5. **CRITICAL: Does evaluation use the dataset's actual ground truth labels — NOT another model's output as ground truth?** This is a common and severe bug.
6. Any potential issues (OOM risk, numerical instability, missing seeds)?

For each issue found, specify: CRITICAL / MAJOR / MINOR and the exact fix.

=== SCOPE LIMITS (these bound what you PROPOSE, never what you look for) ===
Report anything that is actually wrong here — including a rare-looking case, if
this repo actually produces it. Then keep the fix in scope:
1. This is a RESEARCH-WORKFLOW tool, not a security paper. Verification is
   welcome; over-defense is not. Assume a cooperating operator on their own
   machine — a malicious local user is NOT in the threat model.
2. Do NOT propose SHA / hash / content-fingerprint / digest-binding schemes.
   Reporting a real defect in hashing code that already exists is fine.
3. NO speculative machinery: do not add feature flags, migration frameworks,
   compat layers, wrappers, pins, or similar mechanisms unless evidence shows
   a current repo defect they fix or an explicit existing invariant they must
   preserve. "Load-bearing", "compatibility", and "not scaffolding" are labels,
   not evidence. Point to the failing path/artifact or invariant, and check the
   proposal's factual premises, such as whether a named package version exists.
4. NO corner-case obsession: exotic encodings, symlink races, RTL text and
   millisecond races are out of scope unless you can show the case arises here.
5. Where a rubric or checklist is genuinely needed, do not over-mechanize
   judgement. A clear sentence a human reads beats a scored table nobody
   maintains.
Exception: code that runs remote commands, starts a network service, or installs
an MCP server runs on the user's machine with their credentials — trust-boundary
findings there are in scope and the default is strict.
Say plainly when something is correct. Do not manufacture findings.
