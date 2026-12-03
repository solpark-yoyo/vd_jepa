#!/bin/bash
# GRPO 용 VJS triplet DB (B28)
# =====================================================================================================
# Exp: B28 (online) `실험 구축` B20 영상으로 같은 prompt 안 (prompt, chosen, rejected) triplet 을 정확 VJS 로 만든다 (chosen = VJS 큰 쪽)
# 목적: VJS 기반 GRPO (나중) 의 학습 data. B11 에서 seed 짝 VJS 판정이 PC 와 맞지 않았으므로 두 가지로 거름 (미리 정함):
#   (1) |ΔVJS| ≤ B28_MARGIN_STD × (prompt 안 VJS 표준편차) 인 짝은 버림 (2) u_mag (평균 추정 속도) 상대 차 ≤ B28_UMAG_REL 인 짝만.
#   단계 (전체 → margin → margin+u_mag = DB) 마다 B21 의 VideoPhy PC 라벨 일치율·prompt 안 순열 p (+ 이항 p 참고) 를 같이 적음 (DB 라벨은 VJS 만). GRPO 학습은 만들지 않음.
# 판정 기준 (실행 전 미리 정함): 구축 예 = DB 파일·요약이 만들어짐 (짝 0 개여도 파일은 씀). 단계별 짝 수·PC 일치율·prompt 안 순열 p 는 결과로 적음 (판정에 쓰지 않음).
# 선행: B20 (같은 B20_* 값), B21 (VideoPhy PC; B28_NEED_PC=0 이면 없어도 DB 는 만듦)
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_triplets_agree_pc.sh   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 값:      아래 (B20_* 는 _gen_rank_stage.sh 와 같게, B28_*)   몸통: shells/others/physical_aware/vjs_triplets_body.sh
# 결과:    DB workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/vjs_triplets/vpfirst2_seed0x8_256x448x17_m0.5_u0.2/{triplets.jsonl, db_conf.json},
#          요약 vjs_rank/eval/physical_aware/vjs_triplet/first2/m0.5_u0.2/{b28_summary.json, b28_pairs.csv}, u_mag vjs_rank/eval/physical_aware/pgml_metrics/first2/metrics.jsonl
# Env:     4090 공용, conda env vd, GPU_LOCK flock (u_mag 단계만). 추정: u_mag 16 영상 ≈ 1–2 분 (CPU 도 됨), DB 는 CPU 몇 초 → GPU ≈ 0.03 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-GRPO 용 VJS triplet DB}"; TODO_TITLE="B20 영상의 같은 prompt 안 VJS triplet (margin·u_mag 맞춤) + VideoPhy PC 라벨 일치율"
TODO_CRITERION="구축 예 = DB·요약 파일이 만들어짐; 단계별 짝 수·PC 일치율을 결과로 적음 (판정 아님)"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}" B20_BUNDLE="${B20_BUNDLE:-vpfirst2}" B20_N_PROMPTS="${B20_N_PROMPTS:-2}"
export B20_N_SEEDS="${B20_N_SEEDS:-8}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-256}" B20_GEN_W="${B20_GEN_W:-448}" B20_GEN_T="${B20_GEN_T:-17}" B20_NFE="${B20_NFE:-20}"
export B20_JT="${B20_JT:-8}" B20_JSTRIDE="${B20_JSTRIDE:-2}"
export B28_MARGIN_STD="${B28_MARGIN_STD:-0.5}" B28_UMAG_REL="${B28_UMAG_REL:-0.2}" B28_MET_BATCH="${B28_MET_BATCH:-4}" B28_NEED_PC="${B28_NEED_PC:-1}" B28_N_PERM="${B28_N_PERM:-1000}"
source "$(wd_shell common/physical_aware/vjs_triplets_body.sh)" || exit 2
