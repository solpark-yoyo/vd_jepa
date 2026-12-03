#!/bin/bash
# MOTIVE·VoE data 선택 비교 — make_table (online) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; shell 표 research_log/motive_261129/SHELLS.md)
# =====================================================================================================
# Exp:       arm 7 개 (기본) 의 평가를 표로: 주 표 (VideoPhy SA·PC ≥0.5, VideoPhy-2 SA·PC ≥4; 95% CI; 묶음 최고 행 <sup>*</sup>) + 보조 표 (VideoPhy-2 평균·Dynamic degree·PhyGenBench) + VoE vs MOTIVE 판정
# 목적:      base · full FT · random · motion mag · V-JEPA feat · WMReward · MOTIVE w/o MM · MOTIVE · ours (VoE surprise) 를 같은 prompt·seed 영상으로 비교.
# 판정 기준: 표만 만듦 — 판정은 compare.md 첫머리의 결합 판정 (base·random·motion_magnitude 모두보다 PC≥4 CI 하한 > 0) 과 compare_voe_surprise_vs_motive.md
# 규모:      A6000 48 GB 기능 확인 (작은 규모; 판정하지 않음): pool 40 (datasets/openvid/train_64k), query roll·spin × 1, 256×448×33 fps 16, LoRA FT (rep 1, gb 1, max_steps 20), FT seed 0, 평가 vpfirst2
# 선행:      arm shell 들 (baselines/*.sh, ours/*.sh) 의 gen·eval·dd 가 끝나 있어야 함. 몸통 = shells/others/data_curation/motive_body.sh
#            표: workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_tables/<setting>/<arms>_<hash>/{table,aux_table,compare_voe_surprise_vs_motive}.{md,json}
# Run:       bash shells/online/exp_main/data_curation/make_table.sh     arm 고르기: ARMS="base random motive voe_surprise" …
#            실행용 (A6000 12 h 판): CONFIG=a6000_12h GPU=2 bash shells/online/exp_main/data_curation/make_table.sh   (352×640×81 fps 16, NFE 50, LoRA, pool 1000, query 10×5, vpfirst50, rep 5, gb 1; 몸통 머리말)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   smoke: SMOKE=1 … (→ workdir/online/exp_smoke; arm shell 과 같은 크기 env 를 줄 것)   PhyGenBench 보조: STAGES="pgb" … 뒤 TABLE_PGB=1
# Env:       GPU 2·3 만 (GPU=2|3|2,3), YIELD_GPU=0 GPU_WAIT=0, lock workdir/online/_locks/a6000_gpu<n>.lock (SHARE_GPU_LOCK=1 = 공유 실행), conda env vd. 크기·설정 env 는 arm shell 과 같게 (폴더가 그 값으로 정해짐).
# =====================================================================================================
# 1. [Parser]
export MOTIVE_MODE=online ARMS="${ARMS:-base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise}" STAGES="${STAGES:-table}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../others/data_curation/motive_body.sh" "$@"
