#!/bin/bash
# MOTIVE·VoE data 선택 비교의 arm 'vjepa_feat_ftwin' (online) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; 설계 research_log/motive_261129/DESIGN.md, shell 표 SHELLS.md)
# =====================================================================================================
# Exp:       V-JEPA feat (FT 구간): vjepa_feat 과 같은 선택을 pool·query 의 처음 5.0625 초 원자료 (select vjepa_feat --window ft) 로 (2026-12-02; 선택 구간 = 학습 구간)
# 목적:      같은 OpenVid pool·같은 K·같은 FT 설정·FT seed·같은 생성 prompt·gen seed 에서 arm 끼리 VideoPhy·VideoPhy-2 (주 표) 와 Dynamic degree (보조) 를 짝 비교.
# 판정 기준: 참고 arm (결합 판정·최고 표시 밖): compare_vjepa_feat_vs_vjepa_feat_ftwin 의 PC≥4 짝 CI (구간 차이)
# 규모:      CONFIG=a6000_12h 만 (T=81 FPS=16 이 필요; online 기본 T=33 이면 멈춤): 352×640×81 fps 16, NFE 50, LoRA, pool 1000, vpfirst50
# 점수 구간: ftwin clip = 원본 처음 5.0625 초 → 24 fps 122 frame. V-JEPA 2 원자료는 간격 4 (6 fps) 열 31 장을 16 장 window·4 칸씩 → window 4 개, 24 fps frame 0–108 (≈ 0–4.5 초) 만 봄 (나머지 frame 109–121 은 안 봄).
#            FT 는 같은 0–5.0 초를 16 fps 81 frame 으로 봄 (같은 시간대, 같은 frame 은 아님).
# 선행:      ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, evaluator (phyeval·vbench raft), flow (alltracker), V-JEPA 2 (voe), datasets/openvid. 몸통 = shells/others/data_curation/motive_body.sh
# Run:       CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root GPU=3 bash shells/online/exp_main/data_curation/baselines/vjepa_feat_ftwin.sh     (끊기면 같은 명령으로 이어서)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: STAGES="gen eval dd" …
# Env:       GPU 2·3 만 (GPU=2|3|2,3), YIELD_GPU=0 GPU_WAIT=0, lock workdir/online/_locks/a6000_gpu<n>.lock (SHARE_GPU_LOCK=1 = 공유 실행), conda env vd. 크기·설정 env 는 몸통 머리말 (SCALE POOL_N Q_TYPES Q_PER_TYPE H W T FRAC REPEAT GB MAX_STEPS FT_MODE SEEDS EVAL_SET FLOW_MODE …).
# =====================================================================================================
# 1. [Parser]
[[ "${ARMS:-vjepa_feat_ftwin}" == vjepa_feat_ftwin ]] || { echo "[vjepa_feat_ftwin] 이 입구는 ARMS=vjepa_feat_ftwin 만 (지금 '${ARMS}'; 여러 arm 은 run_all.sh)" >&2; exit 2; }
export MOTIVE_MODE=online ARM=vjepa_feat_ftwin ARMS="${ARMS:-vjepa_feat_ftwin}" STAGES="${STAGES:-lists latents valid ftwin voe_ft select db ft gen eval dd}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../../others/data_curation/motive_body.sh" "$@"
