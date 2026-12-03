#!/bin/bash
# MOTIVE·VoE data 선택 비교의 arm 'voe_ftwin' (online) — [motive] 재구현 (arXiv 2601.08828, 2026-11-29; 설계 research_log/motive_261129/DESIGN.md, shell 표 SHELLS.md)
# =====================================================================================================
# Exp:       VoE (FT 구간): voe_surprise 와 같은 선택을 clip 가운데 4 초 대신 FT 가 쓰는 처음 5.0625 초 (ft_window → vjepa_proxy.extract center_sec 0 → select voe --window ft) 점수로 (2026-12-02; 선택 구간 = 학습 구간)
# 목적:      같은 OpenVid pool·같은 K·같은 FT 설정·FT seed·같은 생성 prompt·gen seed 에서 arm 끼리 VideoPhy·VideoPhy-2 (주 표) 와 Dynamic degree (보조) 를 짝 비교.
# 판정 기준: 참고 arm (결합 판정·최고 표시 밖): compare_voe_surprise_vs_voe_ftwin (구간 차이)·compare_voe_ftwin_vs_{motive,random} 의 PC≥4 짝 CI
# 규모:      CONFIG=a6000_12h 만 (T=81 FPS=16 이 필요; online 기본 T=33 이면 멈춤): 352×640×81 fps 16, NFE 50, LoRA, pool 1000, vpfirst50
# 점수 구간: ftwin clip = 원본 처음 5.0625 초 → 24 fps 122 frame. V-JEPA 2 원자료는 간격 4 (6 fps) 열 31 장을 16 장 window·4 칸씩 → window 4 개, 24 fps frame 0–108 (≈ 0–4.5 초) 만 봄 (나머지 frame 109–121 은 안 봄).
#            FT 는 같은 0–5.0 초를 16 fps 81 frame 으로 봄 (같은 시간대, 같은 frame 은 아님).
# 선행:      ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, evaluator (phyeval·vbench raft), flow (alltracker), V-JEPA 2 (voe), datasets/openvid. 몸통 = shells/others/data_curation/motive_body.sh
# Run:       CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root GPU=3 bash shells/online/exp_main/data_curation/ours/voe_ftwin.sh     (끊기면 같은 명령으로 이어서)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: STAGES="gen eval dd" …
# Env:       GPU 2·3 만 (GPU=2|3|2,3), YIELD_GPU=0 GPU_WAIT=0, lock workdir/online/_locks/a6000_gpu<n>.lock (SHARE_GPU_LOCK=1 = 공유 실행), conda env vd. 크기·설정 env 는 몸통 머리말 (SCALE POOL_N Q_TYPES Q_PER_TYPE H W T FRAC REPEAT GB MAX_STEPS FT_MODE SEEDS EVAL_SET FLOW_MODE …).
# =====================================================================================================
# 1. [Parser]
[[ "${ARMS:-voe_ftwin}" == voe_ftwin ]] || { echo "[voe_ftwin] 이 입구는 ARMS=voe_ftwin 만 (지금 '${ARMS}'; 여러 arm 은 run_all.sh)" >&2; exit 2; }
export MOTIVE_MODE=online ARM=voe_ftwin ARMS="${ARMS:-voe_ftwin}" STAGES="${STAGES:-lists latents valid ftwin voe_ft select db ft gen eval dd}"
# 2. [Run]   ([Done] 은 몸통이 찍음)
exec bash "$(dirname "${BASH_SOURCE[0]}")/../../../../others/data_curation/motive_body.sh" "$@"
