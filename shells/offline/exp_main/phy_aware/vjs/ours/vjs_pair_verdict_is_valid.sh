#!/bin/bash
# VJS 짝 판정 타당성 (B11)
# B11: VJS 짝 판정 타당성
# =====================================================================================================
# Exp: B11 (offline, H100) `검증 실험` 같은 prompt 로 만든 생성 영상끼리 Full VJS 가 높은 쪽이 VideoPhy PC (보조 VideoPhy-2 PC) 에서도 높은가
# 목적: VJS-DPO (IDEAS_LATER.md I1) 의 전제 확인 — online 과 같은 code·판정, 표본만 큼.
#   Part 1 (판정): VideoPhy prompt 100 개 (videophy.txt 에서 고르게) × seed 4 = 400 영상 (Wan2.2-TI2V-5B 480×832×97, NFE 50), 짝 600.
#   Part 2 (보조): prompt 마다 원본 하나 (100 개) × reverse·freeze·teleport·vanish·identity (재부호화 대조) → 원본 VJS > 위반 VJS 비율, VideoPhy PC.
# 판정 기준 (실행 전 미리 정함, online 과 같음):
#   예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 % 이고 이항 검정 (H0 50 %, 양쪽) p < 0.05 이고, prompt 마다 VJS 최고 대 최저 짝 (DPO 짝) 의
#        PC 방향 일치율 ≥ 60 %. 아니면 아니오. 유효 짝 (두 부호 모두 0 아님) < 30 이면 판단 불가. 동점은 빼고 셈. VJS 방향 = 클수록 타당.
#   함께 적음: 순열 검정, prompt 단위 부호 검정, Kendall τ, u_mag 맞춘 짝, VideoPhy-2 PC·SA, Part 2.
# 선행: 없음
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_pair_verdict_is_valid.sh   (H100 image 안, ROOT 에서; 끊기면 같은 명령)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN 만)
# 값:      아래 (B11_*)   몸통: shells/others/physical_aware/vjs_pair_verdict_body.sh
# 결과:    workdir/_analysis/physical_aware/B11/{results,eval,record}/ (online 과 같은 꼴), 판정 B11/eval/B11.json
# Env:     H100 80 GB, image vd-jepa:h100, GPU 혼자 씀 (lock·양보 없음). VJS T=16 stride 6 (97 frame 중 96 → 16 장, center), batch 4
#   (B1 offline 근거: T=16 batch 4 ≈ 55–60 GB). 생성 batch 2, CPU_OFFLOAD 0 (_cfg.sh).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="같은 prompt 생성 영상 짝에서 VJS 승패 = VideoPhy PC 승패? (+ 합성 위반 보조)"
TODO_CRITERION="예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 %, 이항 p (양쪽, H0 50 %) < 0.05, top-vs-bottom VJS 짝 PC 일치율 ≥ 60 %; 유효 짝 < 30 이면 판단 불가; Part 2 는 보조"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
export B11_N_PROMPTS="${B11_N_PROMPTS:-100}" B11_N_SEEDS="${B11_N_SEEDS:-4}" B11_SEED0="${B11_SEED0:-0}"
export B11_GEN_H="${B11_GEN_H:-480}" B11_GEN_W="${B11_GEN_W:-832}" B11_GEN_T="${B11_GEN_T:-97}" B11_NFE="${B11_NFE:-50}" B11_GEN_BATCH="${B11_GEN_BATCH:-2}"
export B11_VP_BATCH="${B11_VP_BATCH:-8}" B11_VP2="${B11_VP2:-1}" B11_JT="${B11_JT:-16}" B11_JSTRIDE="${B11_JSTRIDE:-6}" B11_JBATCH="${B11_JBATCH:-4}"
export B11_CLIP_MODEL="${B11_CLIP_MODEL-}" B11_MET_BATCH="${B11_MET_BATCH:-8}"
export B11_VIOL_N="${B11_VIOL_N:-100}" B11_VIOL_TYPES="${B11_VIOL_TYPES:-reverse,freeze,teleport,vanish,identity}" B11_VIOL_FRAC="${B11_VIOL_FRAC:-0.3333}" B11_VIOL_BATCH="${B11_VIOL_BATCH:-8}"
export B11_VJS_SIGN="${B11_VJS_SIGN:-1}" B11_N_PERM="${B11_N_PERM:-10000}" B11_MIN_PAIRS="${B11_MIN_PAIRS:-30}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_pair_verdict_body.sh)" || exit 2
