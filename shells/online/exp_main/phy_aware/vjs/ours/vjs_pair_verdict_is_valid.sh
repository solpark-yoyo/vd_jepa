#!/bin/bash
# VJS 짝 판정 타당성 (B11)
# B11: VJS 짝 판정 타당성
# =====================================================================================================
# Exp: B11 (online) `검증 실험` 같은 prompt 로 만든 생성 영상끼리 Full VJS 가 높은 쪽이 VideoPhy PC (보조 VideoPhy-2 PC) 에서도 높은가
# 목적: VJS-DPO (IDEAS_LATER.md I1) 의 전제 확인. VJS 를 "같은 prompt 안 짝 판정기" 로 쓰려면 짝 승패가 평가기 승패와 맞아야 함.
#   Part 1 (판정): VideoPhy prompt 20 개 (videophy.txt 에서 고르게) × seed 4 = 80 영상 (Wan2.2-TI2V-5B, B9 online 과 같은 256×448×17, NFE 20).
#     prompt 안 모든 짝 C(4,2)=6 (총 120 짝) 에서 ΔVJS 와 ΔPC 의 방향 (−1/0/+1) 일치, prompt 안 Kendall τ, u_mag 맞춘 짝, top-vs-bottom (DPO 짝).
#   Part 2 (보조): Part 1 원본 5 개 (prompt 고르게, 가장 작은 seed) 에 reverse·freeze (1/3 멈춤)·teleport (가운데 1/3 빼고 끝 반복)·vanish
#     (움직임 큰 상자를 중간부터 inpaint) → 원본 VJS > 위반 VJS 비율, 같은 비교를 VideoPhy PC 로. IntPhys 2 는 쓰지 않음.
# 판정 기준 (실행 전 미리 정함):
#   예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 % 이고 이항 검정 (H0 50 %, 양쪽) p < 0.05 이고, prompt 마다 VJS 최고 대 최저 짝 (DPO 짝) 의
#        PC 방향 일치율 ≥ 60 %. 아니면 아니오. 유효 짝 (두 부호 모두 0 아님) < 30 이면 판단 불가.
#   동점 (ΔVJS 또는 ΔPC = 0) 은 일치율·검정에서 빼고 수를 따로 적음. VJS 방향 = 클수록 타당 (B11_VJS_SIGN=1).
#   함께 적음 (판정 밖): 순열 검정 (prompt 안 VJS 섞기; 같은 prompt 짝이 독립이 아님을 반영), prompt 단위 부호 검정, Kendall τ, u_mag 맞춘 짝
#     (|Δu_mag| < 중앙값), VideoPhy-2 PC·VideoPhy SA 로 같은 표 (VideoPhy-2 의 0 = parse 실패 → 결측), VJS 대 u_mag 방향, Part 2 비율·부호 검정.
# 선행: 없음
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_pair_verdict_is_valid.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video 는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_pair_verdict_is_valid.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 (B11_*)   몸통: shells/others/physical_aware/vjs_pair_verdict_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B11/{results/{orig,<위반>}/v<prompt 글 hash>_s<seed>.mp4, eval/{B11.json, B11_table.{csv,json}, B11.png, B11_part{1,2}.json,
#          B11_pairs.csv, B11_videos.csv, B11_violations.csv, <arm>/…}, record/{cond.txt, prompts.csv, orig/gen/ (list.csv·latent; 영상 없음), <arm>/{vjs,videophy}/, stage_times.csv, log/B11.log}}
# Env:     4090 공용, conda env vd, GPU 단계마다 GPU_LOCK flock (~/tmp/gpu4090.lock), measure 는 다른 process 가 오면 양보 (exit 75), nice 10 (_cfg.sh)
#   시간 추정 (B5·B9 online 실측: 생성 ≈ 10 s/video + load 2 분, 정확 VJS T=8 batch 2 ≈ 58.6 s/video, VideoPhy ≈ 5 s/video/bench):
#   Part 1 = 생성 15 분 + VideoPhy·VideoPhy-2 15 분 + VJS 80 × 58.6 s ≈ 78 분; Part 2 = VJS 20 × 58.6 s ≈ 20 분 + VideoPhy 3 분 → GPU ≈ 2.1 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="같은 prompt 생성 영상 짝에서 VJS 승패 = VideoPhy PC 승패? (+ 합성 위반 보조)"
TODO_CRITERION="예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 %, 이항 p (양쪽, H0 50 %) < 0.05, top-vs-bottom VJS 짝 PC 일치율 ≥ 60 %; 유효 짝 < 30 이면 판단 불가; Part 2 는 보조"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
export B11_N_PROMPTS="${B11_N_PROMPTS:-20}" B11_N_SEEDS="${B11_N_SEEDS:-4}" B11_SEED0="${B11_SEED0:-0}"
export B11_GEN_H="${B11_GEN_H:-256}" B11_GEN_W="${B11_GEN_W:-448}" B11_GEN_T="${B11_GEN_T:-17}" B11_NFE="${B11_NFE:-20}" B11_GEN_BATCH="${B11_GEN_BATCH:-2}"
export B11_VP_BATCH="${B11_VP_BATCH:-2}" B11_VP2="${B11_VP2:-1}" B11_JT="${B11_JT:-8}" B11_JSTRIDE="${B11_JSTRIDE:-2}" B11_JBATCH="${B11_JBATCH:-2}"
export B11_CLIP_MODEL="${B11_CLIP_MODEL-}" B11_MET_BATCH="${B11_MET_BATCH:-4}"
export B11_VIOL_N="${B11_VIOL_N:-5}" B11_VIOL_TYPES="${B11_VIOL_TYPES:-reverse,freeze,teleport,vanish}" B11_VIOL_FRAC="${B11_VIOL_FRAC:-0.3333}" B11_VIOL_BATCH="${B11_VIOL_BATCH:-4}"
export B11_VJS_SIGN="${B11_VJS_SIGN:-1}" B11_N_PERM="${B11_N_PERM:-10000}" B11_MIN_PAIRS="${B11_MIN_PAIRS:-30}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_pair_verdict_body.sh)" || exit 2
