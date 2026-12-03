#!/bin/bash
# VJS 의 leading singular value 몇 개까지 물리 정보가 많은가 — scale up (영상 10 → 100), offline H100 (truncated_vjs_beats_full_vjs.sh 의 offline 입력)
# =====================================================================================================
# 실험 목표: leading_sgv_orders_like_pc.sh 와 같은 실험을 영상 100 개로 (online 판 leading_sgv_orders_like_pc_a6000_n100.sh 와 같은 목록 규칙).
# Datasets:  OpenVid (jepa_sample 중 길이 ≥ T/fps 초에서 seed 0 무작위 100), IntPhys 2 (Main, 장면 100 개 × 변형 하나 — Possible·Impossible 반씩, label 기록)
# 결과:      workdir/_analysis/physical_aware/leading_sgv_orders_like_pc_n100/{eval/<dataset>/, record/<dataset>/}
# Run:       bash shells/offline/exp_add/vjs_phy/leading_sgv_orders_like_pc_n100.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령)
# Env:       H100, image vd-jepa:h100. VJS T=16 batch 4; dataset 마다 시간 상한 8 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-VJS leading singular value 분석 (100 개)}"; TODO_TITLE="PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2)"
TODO_CRITERION="구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export LS_DATASETS="${LS_DATASETS:-openvid intphys2}" LS_N="${LS_N:-100}" LS_OV_POOL="${LS_OV_POOL:-jepa_sample}" LS_IP_ONE_PER_SCENE="${LS_IP_ONE_PER_SCENE:-1}" LS_SEED="${LS_SEED:-0}" LS_T="${LS_T:-16}" LS_FPS="${LS_FPS:-4}" LS_BATCH="${LS_BATCH:-4}"
export LS_VP_BATCH="${LS_VP_BATCH:-8}" LS_KS="${LS_KS:-1,2,4,8,16,32,64,128,256,512}" LS_NDCG_K="${LS_NDCG_K:-3}" LS_MAX_HOURS="${LS_MAX_HOURS:-8}"
source "$(wd_shell common/physical_aware/leading_sgv_body.sh)" || exit 2
