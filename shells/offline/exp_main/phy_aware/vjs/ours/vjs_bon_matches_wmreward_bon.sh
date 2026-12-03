#!/bin/bash
# WMReward 재현·VJS reward 교체 (B24)
# =====================================================================================================
# Exp: B24 (offline, H100) `아이디어 설계` WMReward Best-of-N (공식 rejection) 재현 + reward 만 정확 VJS 로 바꾼 arm — online 과 같은 code, 본 config
# 목적: VideoPhy prompt 일부 (prompts_vp10.txt 10 개) × slot 4 × 후보 4 = 160 후보, 480×832×97, NFE 50 (B9 offline 과 같은 생성 설정).
#   scorer = 공식 WMReward code, ViT-L (공식 기본 ViT-g vitg.pt 16.5 GB 는 사용자 확인 뒤 내려받아 B24_VJEPA_CKPT 로 바꿀 수 있으나 wmreward_bon 은 ViT-L builder 만 지원).
# 판정 기준 (실행 전 미리 정함): 표 = arm 마다 VideoPhy PC·SA 평균, arm − base 짝 차·승무패. 구축 판정 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있으면 예.
# 선행: 없음
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon.sh   (H100 image 안)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN·bash -n 만)
# 값:      아래 B24_*   몸통: shells/others/physical_aware/vjs_bon_body.sh
# 결과:    workdir/offline/exp_main/Wan2.2-TI2V-5B-Diffusers/{_data/…/bon_cands, bon_base, bon_wmreward, bon_vjs}/ncand=4/{…, _tables/…/B24, _runs/…/B24}
# Env:     H100 80 GB, image vd-jepa:h100, GPU 혼자. 추정 (실측 아님): 생성 160 × 60–90 s ≈ 3–4 h, VJS T=16 160 × 60–120 s ≈ 3–5 h, WMReward ≈ 0.2 h, VideoPhy ≈ 0.2 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-WMReward 재현·VJS reward 교체}"; TODO_TITLE="같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC"
TODO_CRITERION="구축 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음; 표 = arm 별 PC·SA, arm − base 짝 차"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)

export B24_PROMPT_SRC="${B24_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B24_BUNDLE="${B24_BUNDLE:-vp10}" B24_N_PROMPTS="${B24_N_PROMPTS:-10}"
export B24_N_SLOTS="${B24_N_SLOTS:-4}" B24_SEED0="${B24_SEED0:-0}" B24_N_CAND="${B24_N_CAND:-4}" B24_SEED_STRIDE="${B24_SEED_STRIDE:-1000}"
export B24_GEN_H="${B24_GEN_H:-480}" B24_GEN_W="${B24_GEN_W:-832}" B24_GEN_T="${B24_GEN_T:-97}" B24_NFE="${B24_NFE:-50}" B24_GEN_BATCH="${B24_GEN_BATCH:-2}"
export B24_JT="${B24_JT:-16}" B24_JSTRIDE="${B24_JSTRIDE:-6}" B24_JBATCH="${B24_JBATCH:-4}" B24_VJS_SIGN="${B24_VJS_SIGN:-1}"
export B24_WM_BATCH="${B24_WM_BATCH:-8}" B24_VP_BATCH="${B24_VP_BATCH:-8}"
source "$(wd_shell common/physical_aware/vjs_bon_body.sh)" || exit 2
