#!/bin/bash
# VJS 의 leading singular value 몇 개까지 물리 정보가 많은가 — PC 순서 대 full·근사 VJS 순서 (GT [보조 실험])
# =====================================================================================================
# 실험 목표: VJS 에서 leading singular value 어디까지 physical information 이 많은지 안다.
# Datasets:  실영상 OpenVid (pilot_clips, 공식 caption), unreal sim 영상 IntPhys 2 (Main; caption 이 없어 metadata 로 만든 고정 틀 → 한계)
# 방법:      dataset 마다 영상 ${LS_N} 개 —> 영상마다 full VJS · VideoPhy PC · V-JEPA 2 singular value 전부 —> 저장한 singular value 로 근사 top-k VJS
#            (S_k = Σ_{i≤k} log σ_i, k = ${LS_KS}) —> PC 순서 대 full VJS · 근사 top-k 순서: Kendall τ_b · Spearman ρ (EvalCrafter CVPR 2024,
#            VideoScore EMNLP 2024 의 metric–사람 순위 상관), NDCG@k (Järvelin & Kekäläinen TOIS 2002; 위쪽 순서를 더 무겁게)
# 결과:      dataset 마다 표 eval/<dataset>/sgv_order.csv (행 = full_vjs · approx_top<k>, 열 = τ_b · p · ρ · p · NDCG@k), 영상별 값 sgv_videos.csv
#            workdir/_analysis/physical_aware/leading_sgv_orders_like_pc/{eval,record}/ (분석 실험)
# Run:       bash shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령; 잰 영상은 건너뜀)
# Env:       4090 공용, conda env vd, GPU 단계마다 GPU_LOCK·양보 (_cfg.sh). VJS T=8 batch 2 ≈ 60 s/영상 → 20 영상 ≈ 20 분 + VideoPhy ≈ 5 분
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-VJS leading singular value 분석}"; TODO_TITLE="PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2)"
TODO_CRITERION="구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2   # ROOT 먼저 (Codex batch r21)
export GPU_LOCK="${ROOT:?}/workdir/online/_locks/gpu4090.lock"   # 2026-11-27 (Codex batch r19): lock 은 workdir 안 (예전 ~/tmp/gpu4090.lock 공용 lock 대신 — 4090 의 다른 project 와는 더 이상 이 lock 으로 안 맞춤)
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export LS_DATASETS="${LS_DATASETS:-openvid intphys2}" LS_N="${LS_N:-10}" LS_SEED="${LS_SEED:-0}" LS_T="${LS_T:-8}" LS_FPS="${LS_FPS:-4}" LS_BATCH="${LS_BATCH:-2}"
export LS_VP_BATCH="${LS_VP_BATCH:-4}" LS_KS="${LS_KS:-1,2,4,8,16,32,64,128,256,512}" LS_NDCG_K="${LS_NDCG_K:-3}" LS_MAX_HOURS="${LS_MAX_HOURS:-1}"
source "$(wd_shell common/physical_aware/leading_sgv_body.sh)" || exit 2
