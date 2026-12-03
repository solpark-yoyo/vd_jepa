#!/bin/bash
# VJS leading singular value 분석의 IntPhys 2 짝 측정 — 장면 100 × Possible·Impossible 짝 (261201 TODO leading sgv: truncated_vjs_beats_full_vjs.sh 의 비교 B 입력)
# =====================================================================================================
# 실험 목표: truncated VJS 대 full VJS 를 IntPhys 2 정답 label (짝 정답률·McNemar·DeLong) 로 비교할 입력을 만든다 (leading sgv 와 같은 측정, 목록만 짝).
# Datasets:  IntPhys 2 Main, 장면 ${LS_N} 개 (seed 0) × 같은 pair 번호의 Possible·Impossible = 영상 2·${LS_N} (sgv_order pick --pairs 1; list 에 scene 열)
# 방법:      영상마다 full VJS (T16) · singular value 전부 · VideoPhy PC (VJS 구간) — leading_sgv_body.sh 그대로
# 결과:      workdir/_analysis/physical_aware/leading_sgv_intphys2_pairs/{eval/intphys2/, record/intphys2/{list.csv, vjs/, clips/}}
# Run:       bash shells/offline/exp_add/vjs_phy/leading_sgv_intphys2_pairs.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령)
# Env:       H100, image vd-jepa:h100. VJS T=16 batch 4; 시간 상한 16 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-VJS leading sgv IntPhys 2 짝 측정}"; TODO_TITLE="PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2)"
TODO_CRITERION="구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export LS_DATASETS="${LS_DATASETS:-intphys2}" LS_N="${LS_N:-100}" LS_IP_PAIRS="${LS_IP_PAIRS:-1}" LS_IP_ONE_PER_SCENE="${LS_IP_ONE_PER_SCENE:-0}" LS_SEED="${LS_SEED:-0}" LS_T="${LS_T:-16}" LS_FPS="${LS_FPS:-4}" LS_BATCH="${LS_BATCH:-4}"
export LS_VP_BATCH="${LS_VP_BATCH:-8}" LS_KS="${LS_KS:-1,2,4,8,16,32,64,128,256,512}" LS_NDCG_K="${LS_NDCG_K:-3}" LS_MAX_HOURS="${LS_MAX_HOURS:-16}"
source "$(wd_shell common/physical_aware/leading_sgv_body.sh)" || exit 2
