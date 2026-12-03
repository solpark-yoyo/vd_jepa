#!/bin/bash
# MOTIVE·VoE data 선택 비교의 arm 'vjepa_feat' (offline) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; 설계 research_log/motive_261129/DESIGN.md, shell 표 SHELLS.md)
# =====================================================================================================
# Exp:       V-JEPA feat (MOTIVE Table 1 baseline): pool·query clip 의 V-JEPA 2 embedding (vjepa_proxy.extract v2 의 feat_s4f) 으로 query 유사도 다수결 (τ = TAU pct) 상위 K 로 FT (select vjepa_feat --mode query) — 2026-11-30 추가 baseline (STAGES 에 voe (pool 원자료)·vjq (query 원자료) 가 필요)
# 목적:      같은 OpenVid pool·같은 K·같은 FT 설정·FT seed·같은 생성 prompt·gen seed 에서 arm 끼리 VideoPhy·VideoPhy-2 (주 표) 와 Dynamic degree (보조) 를 짝 비교.
# 판정 기준: 참고 비교 arm (결합 판정 밖): compare_voe_surprise_vs_vjepa_feat 의 PC≥4 판정 + compare.md 참고 줄
# 규모:      H100×4. SCALE=p1k (기본): pool 1000 → 선택 arm 마다 100 clip, query 10 type × 5, 480×832×81 fps 16, full FT lr 1e-5 rep 50 gb 4 (요약본 기준, 확인 안 됨), FT seed 0 1 2, 평가 vpfirst100 (같은 영상을 VideoPhy-2 로도), gen seed 1 개. SCALE=paper: pool 10000, 평가 vpfirst50
# 선행:      ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, evaluator (phyeval·vbench raft), flow (alltracker), V-JEPA 2 (voe), datasets/openvid. 몸통 = shells/others/data_curation/motive_body.sh
# Run:       GPUS=0,1,2,3 bash shells/offline/exp_main/data_curation/baselines/vjepa_feat.sh     (끊기면 같은 명령으로 이어서; 공용 lists·latents·valid·flow·grads·voe 는 한 번만 만들고 다른 arm 이 다시 씀)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: STAGES="gen eval dd" …   smoke: SMOKE=1 POOL_N=4 Q_PER_TYPE=1 T=17 … (→ workdir/offline/exp_smoke)
# Env:       H100 80 GB × 4 (GPUS, NUM_GPUS=4), image vd-jepa:h100. 크기·설정 env 는 몸통 머리말 (SCALE POOL_N Q_TYPES Q_PER_TYPE H W T FRAC REPEAT GB MAX_STEPS FT_MODE SEEDS EVAL_SET FLOW_MODE …).
# =====================================================================================================
# 1. [Parser]
export MOTIVE_MODE=offline ARM=vjepa_feat ARMS="${ARMS:-vjepa_feat}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../../others/data_curation/motive_body.sh" "$@"
