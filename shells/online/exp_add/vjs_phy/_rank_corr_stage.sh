#!/bin/bash
# VJS 와 PC·WMReward 상관 (B21)
# =====================================================================================================
# Exp: B21 (online) `검증 실험` B20 영상에서 정확 VJS 순위가 VideoPhy PC (B8 평가기) 와 WMReward reward (공식 scorer 의 −surprise) 와 같은 쪽인가
# 목적: VJS 를 생성 영상의 물리 판정기로 쓸 수 있는지 (B11 의 짝 판정 결과를 순위 상관으로 다시) + 기존 world-model reward (WMReward) 와의 관계.
#   online 은 code 끝까지 (prompt 2 × seed 8 = 16 영상, 판정 안 함).
# 판정 기준 (실행 전 미리 정함; offline 에서만 판정): 예 = VideoPhy PC 의 prompt 안 Spearman ρ (VJS 대 PC) 평균 > 0, seed 묶음 순열 검정 (같은 seed 순열을 모든 prompt 에; 양쪽) p < 0.05,
#   상위 − 하위 PC 평균 > 0 이고 그 차의 seed 묶음 순열 p (양쪽) < 0.05 (MWU 는 참고). 유효 prompt < B21_MIN_PROMPTS 면 판단 불가. online (B21_JUDGE=0) = '판정 안 함'.
#   함께 적음: VJS 대 WMReward reward·VideoPhy SA·VideoPhy-2 PC 의 같은 지표, 전체 ρ, prompt 별 상위−하위 부호.
# 선행: B20 (같은 B20_* 값; 영상·정확 VJS·순위)
# Run:     bash shells/online/exp_add/vjs_phy/_rank_corr_stage.sh   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령, 평가기마다 끝난 영상은 건너뜀)
# 값:      아래 (B20_* 는 _gen_rank_stage.sh 와 같게, B21_*)   몸통: shells/others/physical_aware/gen_rank_corr_body.sh
# 결과:    vjs_rank/{eval/physical_aware/{videophy,videophy2}/first2/, eval/physical_aware/vjs_corr/first2/b21_{corr.json,corr.csv,videos.csv},
#          record/videophy/first2/{videophy/, wmreward/{candidates.csv,scores.jsonl,condition.json}, captions.csv, b21_cond.txt}}, 판정 …/_runs/physical_aware/B21/eval/B21.json
# Env:     4090 공용, conda env vd, GPU_LOCK flock, nice 10. 추정: VideoPhy 16 × 5 s + load ≈ 3 분, VideoPhy-2 ≈ 3 분, WMReward (ViT-L) 16 × 1 s + load ≈ 2 분
#   → GPU ≈ 0.15 h, peak ≈ VideoPhy 평가기 크기 (B8·B11 online 과 같음, 24 GB 안).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS 와 PC·WMReward 상관}"; TODO_TITLE="B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차)"
TODO_CRITERION="예 (offline) = PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05; online 은 판정 안 함"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}" B20_BUNDLE="${B20_BUNDLE:-vpfirst2}" B20_N_PROMPTS="${B20_N_PROMPTS:-2}"
export B20_N_SEEDS="${B20_N_SEEDS:-8}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-256}" B20_GEN_W="${B20_GEN_W:-448}" B20_GEN_T="${B20_GEN_T:-17}" B20_NFE="${B20_NFE:-20}"
export B20_JT="${B20_JT:-8}" B20_JSTRIDE="${B20_JSTRIDE:-2}"
export B21_VP_CHUNK="${B21_VP_CHUNK:-32}" B21_VP2="${B21_VP2:-1}" B21_VP_BATCH="${B21_VP_BATCH:-2}" B21_WM_BATCH="${B21_WM_BATCH:-4}" B21_N_PERM="${B21_N_PERM:-1000}"
export B21_JUDGE="${B21_JUDGE:-0}" B21_MIN_PROMPTS="${B21_MIN_PROMPTS:-2}"
source "$(wd_shell common/physical_aware/gen_rank_corr_body.sh)" || exit 2
