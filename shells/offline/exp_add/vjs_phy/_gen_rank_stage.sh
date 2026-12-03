#!/bin/bash
# 생성 영상 VJS 측정·상하위 선별 (B20)
# =====================================================================================================
# Exp: B20 (offline, H100 80 GB) `실험 구축` 같은 prompt × 여러 seed 생성 영상 (Wan2.2-TI2V-5B, LoRA 없음) 의 정확 VJS 순위·상위/하위 목록 — online 과 같은 code, 본 config
# 목적: B21·B28 의 본 실험 입력. VideoPhy 공식 prompt 일부 (prompts_vp10.txt = videophy.txt 344 개 중 34 개마다 1 = 10 개) × seed 100 (0–99) = 1,000 영상,
#   공식 해상도 480×832×97, NFE 50 (B9·B11 offline 과 같은 생성 설정). 정확 VJS T=16 stride 6 (97 frame 중 96 → 16 장, center), batch 4. 상위·하위 10 개.
# 판정 기준 (실행 전 미리 정함, online 과 같음): 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 B20_TOPK 개 목록.
# 선행: 없음
# Run:     bash shells/offline/exp_add/vjs_phy/_gen_rank_stage.sh   (H100 image 안, ROOT 에서; 끊기면 같은 명령)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN·bash -n 만)
# 값:      아래 B20_*   몸통: shells/others/physical_aware/gen_rank_body.sh
# 결과:    workdir/offline/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/{results/videophy, eval/physical_aware/vjs/10, record/videophy/10}, 판정 …/_runs/physical_aware/B20/eval/B20.json
# Env:     H100 80 GB, image vd-jepa:h100, GPU 혼자 씀 (lock·양보 없음). 추정 (실측 아님): 생성 480×832×97·50 step ≈ 60–90 s/영상 → 17–25 h,
#   VJS T=16 batch 4 (B1 offline 근거 ≈ 55–60 GB) ≈ 60–120 s/영상 → 17–33 h. 길면 B20_N_SEEDS 를 줄여 먼저 (같은 폴더에서 이어서 늘릴 수 없음: seed 수가 setting 이름).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-생성 영상 VJS 측정·상하위 선별}"; TODO_TITLE="같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록"
TODO_CRITERION="예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B20_BUNDLE="${B20_BUNDLE:-vp10}" B20_N_PROMPTS="${B20_N_PROMPTS:-10}"
export B20_N_SEEDS="${B20_N_SEEDS:-100}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-480}" B20_GEN_W="${B20_GEN_W:-832}" B20_GEN_T="${B20_GEN_T:-97}" B20_NFE="${B20_NFE:-50}"
export B20_JT="${B20_JT:-16}" B20_JSTRIDE="${B20_JSTRIDE:-6}"
export B20_GEN_BATCH="${B20_GEN_BATCH:-2}" B20_JBATCH="${B20_JBATCH:-4}" B20_TOPK="${B20_TOPK:-10}" B20_VJS_SIGN="${B20_VJS_SIGN:-1}"
source "$(wd_shell common/physical_aware/gen_rank_body.sh)" || exit 2
