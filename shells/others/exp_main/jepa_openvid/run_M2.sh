#!/bin/bash
# =====================================================================================================
# Exp: JEPA-OpenVid M2 — 시간 변형 paired 분석
# 목적: reverse·shuffle·freeze·hflip 변형에 score 가 반응하는지 (시간 구조를 보는 양인지) 확인하고자 한다
# 판정 기준: 변형 대 원본 Δ<0 비율·Wilcoxon (Holm), hflip 대조
# 선행: M0 통과
# 단계: _run_main.sh R104 R201–R205
# Run:     bash shells/others/exp_main/jepa_openvid/run_M2.sh [--fg] [--force] [이름=값 …]   (ROOT 에서; 예 N_MAIN=500 N_SUB=100 JAC_CHUNK=32)
# Detach:  기본이 백그라운드 (nohup, pid → workdir/exp_main/jepa_openvid/milestones/runs.pid); --fg 면 전경
# Dry-run: DRY_RUN=1 bash shells/others/exp_main/jepa_openvid/run_M2.sh   (명령만 출력, 전경)
# Env:     DATA_ROOT (기본 datasets/openvid/jepa_sample; PS_DATA_ROOT 가 있으면 $PS_DATA_ROOT/openvid_jepa_sample), LIST, MODEL_KEY,
#          B_PYTHON, CUDA_VISIBLE_DEVICES (GPU 하나에 shard 하나), MAX_GPU_HOURS (기본 48)
# 결과:    workdir/exp_main/jepa_openvid/milestones/{results/M2.json, logs/M2.log}, clip 별 score = workdir/jepa_score/videos=<DATA_NAME>/…
# =====================================================================================================
# 1. [Parser]  값은 _milestone.sh (N_MAIN N_SUB T_MAIN T_ALT CHUNK_ALT) 와 _cfg.sh (측정 조건) 가 읽는다
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
# 2. [Run]
exec bash "${HERE}/_milestone.sh" M2 "$@"
