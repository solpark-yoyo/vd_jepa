#!/bin/bash
# VJS 와 PC·WMReward 상관 (B21)
# =====================================================================================================
# Exp: B21 (offline, H100) `검증 실험` B20 offline 영상 (vp10 × seed 100) 에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward — online 과 같은 code, 판정함
# 목적: VJS 를 생성 영상의 물리 판정기로 쓸 수 있는지, WMReward 와 같은 쪽인지.
# 판정 기준 (실행 전 미리 정함): 예 = VideoPhy PC 의 prompt 안 Spearman ρ 평균 > 0, seed 묶음 순열 검정 (양쪽, 10,000 번) p < 0.05, 상위 10 − 하위 10 PC 평균 > 0,
#   그 차의 seed 묶음 순열 p (양쪽) < 0.05 (MWU 는 참고). 아니면 아니오. 유효 prompt < 5 면 판단 불가.
# 선행: B20 offline (같은 B20_* 값)
# Run:     bash shells/offline/exp_add/vjs_phy/_rank_corr_stage.sh   (H100 image 안)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN·bash -n 만)
# 값:      아래   몸통: shells/others/physical_aware/gen_rank_corr_body.sh
# 결과:    workdir/offline/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/{videophy,videophy2,vjs_corr}/10/, 판정 …/_runs/physical_aware/B21/eval/B21.json
# Env:     H100 80 GB, image vd-jepa:h100. 추정: VideoPhy·VideoPhy-2 1,000 × ≈ 3 s ≈ 1.5 h, WMReward 1,000 × ≈ 2 s ≈ 0.6 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS 와 PC·WMReward 상관}"; TODO_TITLE="B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차)"
TODO_CRITERION="예 = PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05; 유효 prompt < 5 면 판단 불가"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B20_BUNDLE="${B20_BUNDLE:-vp10}" B20_N_PROMPTS="${B20_N_PROMPTS:-10}"
export B20_N_SEEDS="${B20_N_SEEDS:-100}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-480}" B20_GEN_W="${B20_GEN_W:-832}" B20_GEN_T="${B20_GEN_T:-97}" B20_NFE="${B20_NFE:-50}"
export B20_JT="${B20_JT:-16}" B20_JSTRIDE="${B20_JSTRIDE:-6}"
export B21_VP_CHUNK="${B21_VP_CHUNK:-32}" B21_VP2="${B21_VP2:-1}" B21_VP_BATCH="${B21_VP_BATCH:-8}" B21_WM_BATCH="${B21_WM_BATCH:-8}" B21_N_PERM="${B21_N_PERM:-10000}"
export B21_JUDGE="${B21_JUDGE:-1}" B21_MIN_PROMPTS="${B21_MIN_PROMPTS:-5}"
source "$(wd_shell common/physical_aware/gen_rank_corr_body.sh)" || exit 2
