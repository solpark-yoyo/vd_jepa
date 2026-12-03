# aris_ps_v0 project (ARIS 8f49392 + ps overlay)

- This folder is an ARIS project root created by `ps/new_project_root.sh`. Skills, tools and templates are symlinks to the harness root; `.aris/` is local to this folder.
- Two stages:
  - **Stage A (online 4090, geonsoo-MS-7D67)**: `/idea-discovery` → `/ps-select-ideas` → `/ps-1st-build-idea` per idea. Reviewer = Codex (`.aris/reviewer.json`, gpt-6-astra) via project-local `.aris/mcp-codex.json`.
  - **Stage B (air-gapped offline server)**: `/ps-offline-loop` per idea. Reviewer = internal DeepSeek through `python3 ps/llm_chat.py`. No internet, no pip, no Codex.
- Settings: `ps/config.env`. Never put API keys in files.

## GPU rule (user instruction, both machines)
- Existing (other people's) GPU processes always have priority. Never kill or touch them.
- Start our GPU work only after the target GPU has had no other compute process for `GPU_IDLE_MIN` (30) continuous minutes — always via `ps/gpu_wait_then.sh`.
- Kill only our own runs via `ps/kill_own.sh`.

## Environment
- gpu: local (both stages; GPU ids come from `CUDA_VISIBLE_DEVICES` set by the ps scripts)
- Data root: `$PS_DATA_ROOT`, checkpoint root: `$PS_CKPT_ROOT` (env vars, set per machine in ps/config.env)
- Target server / image (user rules 2026-11-13): `TARGET_SERVER` in ps/config.env (default H100) → `ps/server_profiles.sh` maps it to a base image, python/torch and a reference Dockerfile (A100/H100 → ddiff-base cu12.4.1, ref div_prf; B300 → ddiff-base cu13.3.0, ref t35-v41, ready image t35-v41). Do not install packages. A ready image with all packages → use it as is; only some packages missing → still fine; dependency differs, or the server has no ready image → `ps/stage_a.sh` builds one run image `aris-ps-<RUN_ID>:<server>` FROM the base (ps/make_dockerfile.sh), re-runs smoke in it, and makes the `ddiff diff <base> <image>` tar (DockerDiff). Claude never writes Dockerfiles or builds. Offline: `ddiff load <tar>` on the same base, then run stage_b.sh inside that image.
