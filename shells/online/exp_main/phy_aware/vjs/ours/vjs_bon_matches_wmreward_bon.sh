#!/bin/bash
# WMReward 재현·VJS reward 교체 (B24)
# =====================================================================================================
# Exp: B24 (online) `아이디어 설계` WMReward (arXiv 2601.10553, facebookresearch/WMReward) 의 Best-of-N (공식 rejection sampling) 을 Wan2.2-TI2V-5B 에서 재현하고,
#      같은 후보 묶음에서 reward 만 정확 VJS 로 바꾼 arm 을 더함 (arm: base = 후보 0 · wmreward = argmin surprise · vjs = argmax VJS)
# 목적: VJS 를 inference-time reward 로 쓸 때 WMReward 대비 어떤가 (재학습 없음). online = code 끝까지: VideoPhy 앞 2 prompt × slot 2 × 후보 4, 256×448×17, NFE 20.
#   공식 code 그대로: 후보 surprise = utils_local/third_party/WMReward (commit f2af537) utils.compute_vjepa_loss_sliding_window (rejection 설정 window 16·ctx 8·stride 4·max),
#   선택 = np.argmin. 바꾼 점: 생성기 MAGI-1 (I2V, 24B) → Wan2.2-TI2V-5B T2V, scorer ViT-g (16.5 GB, 내려받지 않음) → 이미 있는 ViT-L (출처 SOURCE_WMReward.md, CC BY-NC 4.0).
# 판정 기준 (실행 전 미리 정함): online 은 구축 확인 = 세 arm 의 선택·VideoPhy 점수·표가 모든 slot 에 있으면 예 (비교 판정 안 함).
#   offline 본 실험 판정 = vjs arm 의 PC − wmreward arm 의 PC (같은 slot 짝) 평균 > 0 (보고만, 이번 TODO 범위 밖).
# 선행: 없음 (B13 code 의 wmreward_bon 을 씀; B13 결과는 쓰지 않음)
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon.sh   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령, 끝난 후보·점수는 건너뜀)
# 값:      아래 B24_*   몸통: shells/others/physical_aware/vjs_bon_body.sh (+ _stage.sh)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/{_data/physical_aware/bon_cands/<setting>_ncand4_stride1000/ (후보·점수),
#          bon_base, bon_wmreward, bon_vjs}/ncand=4/{…}/{results/videophy, eval/physical_aware/videophy/first2, record/videophy/first2},
#          표 …/_tables/physical_aware/videophy/vpfirst2_seed0x2_256x448x17/B24/ncand4_stride1000/b24_table.{csv,json}, 판정 …/_runs/physical_aware/B24/eval/B24.json
# Env:     4090 공용, conda env vd, GPU_LOCK flock, nice 10. 추정: 후보 16 영상 × 10 s + load 4 번 × 2 분 ≈ 11 분, WMReward 16 × 1 s + load ≈ 2 분,
#   정확 VJS 16 × 58.6 s ≈ 16 분, VideoPhy 3 arm × (4 영상 + load) ≈ 5 분 → GPU ≈ 0.55 h, peak ≈ 11 GB (생성).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-WMReward 재현·VJS reward 교체}"; TODO_TITLE="같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC"
TODO_CRITERION="online 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음 (구축); 비교 판정은 offline"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)

export B24_PROMPT_SRC="${B24_PROMPT_SRC:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}" B24_BUNDLE="${B24_BUNDLE:-vpfirst2}" B24_N_PROMPTS="${B24_N_PROMPTS:-2}"
export B24_N_SLOTS="${B24_N_SLOTS:-2}" B24_SEED0="${B24_SEED0:-0}" B24_N_CAND="${B24_N_CAND:-4}" B24_SEED_STRIDE="${B24_SEED_STRIDE:-1000}"
export B24_GEN_H="${B24_GEN_H:-256}" B24_GEN_W="${B24_GEN_W:-448}" B24_GEN_T="${B24_GEN_T:-17}" B24_NFE="${B24_NFE:-20}" B24_GEN_BATCH="${B24_GEN_BATCH:-2}"
export B24_JT="${B24_JT:-8}" B24_JSTRIDE="${B24_JSTRIDE:-2}" B24_JBATCH="${B24_JBATCH:-2}" B24_VJS_SIGN="${B24_VJS_SIGN:-1}"
export B24_WM_BATCH="${B24_WM_BATCH:-4}" B24_VP_BATCH="${B24_VP_BATCH:-2}"
source "$(wd_shell common/physical_aware/vjs_bon_body.sh)" || exit 2
