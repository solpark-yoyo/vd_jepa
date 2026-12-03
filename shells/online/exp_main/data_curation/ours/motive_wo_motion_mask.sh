#!/bin/bash
# MOTIVE·VoE data 선택 비교의 arm 'motive_wo_motion_mask' (online) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; 설계 research_log/motive_261129/DESIGN.md, shell 표 SHELLS.md)
# =====================================================================================================
# Exp:       MOTIVE 에서 motion mask 를 뺀 (--mask none) 기여도로 고른 K 로 FT (ablation)
# 목적:      같은 OpenVid pool·같은 K·같은 FT 설정·FT seed·같은 생성 prompt·gen seed 에서 arm 끼리 VideoPhy·VideoPhy-2 (주 표) 와 Dynamic degree (보조) 를 짝 비교.
# 판정 기준: motive − motive_wo_motion_mask 의 PC≥4 짝 CI 하한 > 0 이면 motion mask 의 기여 (compare.md)
# 규모:      A6000 48 GB 기능 확인 (작은 규모; 판정하지 않음): pool 40 (datasets/openvid/train_64k), query roll·spin × 1, 256×448×33 fps 16, LoRA FT (rep 1, gb 1, max_steps 20), FT seed 0, 평가 vpfirst2
# 선행:      ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, evaluator (phyeval·vbench raft), flow (alltracker), V-JEPA 2 (voe), datasets/openvid. 몸통 = shells/others/data_curation/motive_body.sh
# Run:       GPU=2 bash shells/online/exp_main/data_curation/ours/motive_wo_motion_mask.sh     (끊기면 같은 명령으로 이어서; 공용 lists·latents·valid·flow·grads·voe 는 한 번만 만들고 다른 arm 이 다시 씀)
#            실행용 (A6000 12 h 판): CONFIG=a6000_12h GPU=2 bash shells/online/exp_main/data_curation/ours/motive_wo_motion_mask.sh   (352×640×81 fps 16, NFE 50, LoRA, pool 1000, query 10×5, vpfirst50, rep 5, gb 1; 몸통 머리말)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: STAGES="gen eval dd" …   smoke: SMOKE=1 POOL_N=4 Q_PER_TYPE=1 T=17 … (→ workdir/online/exp_smoke)
# Env:       GPU 2·3 만 (GPU=2|3|2,3), YIELD_GPU=0 GPU_WAIT=0, lock workdir/online/_locks/a6000_gpu<n>.lock (SHARE_GPU_LOCK=1 = 공유 실행), conda env vd. 크기·설정 env 는 몸통 머리말 (SCALE POOL_N Q_TYPES Q_PER_TYPE H W T FRAC REPEAT GB MAX_STEPS FT_MODE SEEDS EVAL_SET FLOW_MODE …).
# =====================================================================================================
# 1. [Parser]
export MOTIVE_MODE=online ARM=motive_wo_motion_mask ARMS="${ARMS:-motive_wo_motion_mask}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../../others/data_curation/motive_body.sh" "$@"
