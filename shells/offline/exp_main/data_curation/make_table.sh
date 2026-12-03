#!/bin/bash
# MOTIVE·VoE data 선택 비교 — make_table (offline) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; shell 표 research_log/motive_261129/SHELLS.md)
# =====================================================================================================
# Exp:       arm 7 개 (기본) 의 평가를 표로: 주 표 (VideoPhy SA·PC ≥0.5, VideoPhy-2 SA·PC ≥4; 95% CI; 묶음 최고 행 <sup>*</sup>) + 보조 표 (VideoPhy-2 평균·Dynamic degree·PhyGenBench) + VoE vs MOTIVE 판정
# 목적:      base · full FT · random · motion mag · V-JEPA feat · WMReward · MOTIVE w/o MM · MOTIVE · ours (VoE surprise) 를 같은 prompt·seed 영상으로 비교.
# 판정 기준: 표만 만듦 — 판정은 compare.md 첫머리의 결합 판정 (base·random·motion_magnitude 모두보다 PC≥4 CI 하한 > 0) 과 compare_voe_surprise_vs_motive.md
# 규모:      H100×4. SCALE=p1k (기본): pool 1000 → 선택 arm 마다 100 clip, query 10 type × 5, 480×832×81 fps 16, full FT lr 1e-5 rep 50 gb 4 (요약본 기준, 확인 안 됨), FT seed 0 1 2, 평가 vpfirst100 (같은 영상을 VideoPhy-2 로도), gen seed 1 개. SCALE=paper: pool 10000, 평가 vpfirst50
# 선행:      arm shell 들 (baselines/*.sh, ours/*.sh) 의 gen·eval·dd 가 끝나 있어야 함. 몸통 = shells/others/data_curation/motive_body.sh
#            표: workdir/offline/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_tables/<setting>/<arms>_<hash>/{table,aux_table,compare_voe_surprise_vs_motive}.{md,json}
# Run:       bash shells/offline/exp_main/data_curation/make_table.sh     arm 고르기: ARMS="base random motive voe_surprise" …
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   smoke: SMOKE=1 … (→ workdir/offline/exp_smoke; arm shell 과 같은 크기 env 를 줄 것)   PhyGenBench 보조: STAGES="pgb" … 뒤 TABLE_PGB=1
# Env:       H100 80 GB × 4 (GPUS, NUM_GPUS=4), image vd-jepa:h100. 크기·설정 env 는 arm shell 과 같게 (폴더가 그 값으로 정해짐).
# =====================================================================================================
# 1. [Parser]
export MOTIVE_MODE=offline ARMS="${ARMS:-base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise}" STAGES="${STAGES:-table}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../others/data_curation/motive_body.sh" "$@"
