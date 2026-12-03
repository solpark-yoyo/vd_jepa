#!/bin/bash
# GRPO 용 VJS triplet DB (B28)
# =====================================================================================================
# Exp: B28 (offline, H100) `실험 구축` B20 offline 영상 (vp10 × seed 100) 의 같은 prompt 안 VJS triplet DB — online 과 같은 code
# 목적: GRPO 학습 data (prompt 당 C(100,2) = 4,950 짝 → margin·u_mag 맞춤). 단계마다 VideoPhy PC 라벨 일치율·이항 p.
# 판정 기준 (실행 전 미리 정함): 구축 예 = DB·요약이 만들어짐. 함께 적음: 단계별 짝 수·PC 일치율 (≥ 0.6 이고 prompt 안 순열 p < 0.05 이면 GRPO 라벨로 쓸 만함 — 참고).
# 선행: B20·B21 offline (같은 B20_* 값)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_triplets_agree_pc.sh   (H100 image 안)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN·bash -n 만)
# 값:      아래   몸통: shells/others/physical_aware/vjs_triplets_body.sh
# 결과:    workdir/offline/exp_main/Wan2.2-TI2V-5B-Diffusers/{_data/physical_aware/vjs_triplets/…, vjs_rank/eval/physical_aware/vjs_triplet/10/}
# Env:     H100 80 GB, image vd-jepa:h100. 추정: u_mag 1,000 영상 ≈ 0.3 h, DB CPU 몇 분.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-GRPO 용 VJS triplet DB}"; TODO_TITLE="B20 영상의 같은 prompt 안 VJS triplet (margin·u_mag 맞춤) + VideoPhy PC 라벨 일치율"
TODO_CRITERION="구축 예 = DB·요약 파일이 만들어짐; 단계별 짝 수·PC 일치율을 결과로 적음"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B20_BUNDLE="${B20_BUNDLE:-vp10}" B20_N_PROMPTS="${B20_N_PROMPTS:-10}"
export B20_N_SEEDS="${B20_N_SEEDS:-100}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-480}" B20_GEN_W="${B20_GEN_W:-832}" B20_GEN_T="${B20_GEN_T:-97}" B20_NFE="${B20_NFE:-50}"
export B20_JT="${B20_JT:-16}" B20_JSTRIDE="${B20_JSTRIDE:-6}"
export B28_MARGIN_STD="${B28_MARGIN_STD:-0.5}" B28_UMAG_REL="${B28_UMAG_REL:-0.2}" B28_MET_BATCH="${B28_MET_BATCH:-8}" B28_NEED_PC="${B28_NEED_PC:-1}" B28_N_PERM="${B28_N_PERM:-10000}"
source "$(wd_shell common/physical_aware/vjs_triplets_body.sh)" || exit 2
