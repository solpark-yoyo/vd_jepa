#!/bin/bash
# =====================================================================================================
# Exp: JEPA-OpenVid M0 — GPU sanity
# 목적: 진짜 가중치를 온라인 기준 (examples/assets/jepa_openvid/ref_*.npz) 과 CPU·GPU 로 대조하고, 표본 clip 이 전부 읽히는지, clip 하나의 시간·peak VRAM 을 보고 M1–M3 clip 수를 GPU 시간 상한에 맞춘다
# 판정 기준: results/M0.json 의 gate.pass (기준 대조 통과 + census 0 실패 + run_check 통과)
# 선행: 없음
# 단계: 기준 대조 → census → shells/others/check/run_check.sh → results/budget.json
# Run:     bash shells/others/exp_main/jepa_openvid/run_M0.sh [--fg] [--force] [이름=값 …]   (ROOT 에서; 예 N_MAIN=500 N_SUB=100 JAC_CHUNK=32)
# Detach:  기본이 백그라운드 (nohup, pid → workdir/exp_main/jepa_openvid/milestones/runs.pid); --fg 면 전경
# Dry-run: DRY_RUN=1 bash shells/others/exp_main/jepa_openvid/run_M0.sh   (명령만 출력, 전경)
# Env:     DATA_ROOT (기본 datasets/openvid/jepa_sample; PS_DATA_ROOT 가 있으면 $PS_DATA_ROOT/openvid_jepa_sample), LIST, MODEL_KEY,
#          B_PYTHON, CUDA_VISIBLE_DEVICES (GPU 하나에 shard 하나), MAX_GPU_HOURS (기본 48)
# 결과:    workdir/exp_main/jepa_openvid/milestones/{results/M0.json, logs/M0.log}, clip 별 score = workdir/jepa_score/videos=<DATA_NAME>/…
# =====================================================================================================
# 1. [Parser]  값은 _milestone.sh (N_MAIN N_SUB T_MAIN T_ALT CHUNK_ALT) 와 _cfg.sh (측정 조건) 가 읽는다
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# 2. [Run]
exec bash "${HERE}/_milestone.sh" M0 "$@"
