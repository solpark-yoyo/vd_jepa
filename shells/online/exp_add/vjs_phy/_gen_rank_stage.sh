#!/bin/bash
# 생성 영상 VJS 측정·상하위 선별 (B20)
# =====================================================================================================
# Exp: B20 (online) `실험 구축` 같은 prompt 를 여러 seed 로 만든 생성 영상 (Wan2.2-TI2V-5B, LoRA 없음) 의 정확 VJS 를 재고 prompt 안 VJS 순위로 상위·하위 목록을 만든다
# 목적: B21 (VJS 대 PC·WMReward 상관)·B28 (GRPO triplet DB) 의 입력 영상 묶음과 VJS 순위 만들기. online = code 가 결과 파일까지 도는지 (작은 config).
#   VideoPhy 공식 prompt (videophy.txt) 앞 2 개 × seed 8 (0–7) = 16 영상, 256×448×17, NFE 20 (B9·B11 online 과 같은 생성 설정).
#   정확 VJS = jepa_score/measure.py (window center, T 8 stride 2; B11 online 과 같음). 상위·하위 = prompt 안 VJS 순위 1–2 / 7–8.
# 판정 기준 (실행 전 미리 정함): 예 = 모든 영상에 유한한 정확 VJS 가 있고 prompt 마다 상위·하위 B20_TOPK 개 목록이 만들어짐 (구축 완료). 아니면 실패.
# 선행: 없음
# Run:     bash shells/online/exp_add/vjs_phy/_gen_rank_stage.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 영상·VJS 는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_add/vjs_phy/_gen_rank_stage.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 B20_* (환경변수로 덮어씀; B21·B28 run 의 B20_* 와 같아야 같은 폴더)   몸통: shells/others/physical_aware/gen_rank_body.sh (+ _gen_rank_frame.sh, _stage.sh)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/{results/videophy/v<hash>_s<seed>.mp4, eval/physical_aware/vjs/first2/b20_{ranks,top,bottom}.csv·b20_summary.json,
#          record/videophy/first2/{gen/, vjs/, b20_cond.txt, b20_stage_times.csv}}, 판정 …/_runs/physical_aware/B20/eval/B20.json, log …/B20/record/log/B20.log
# Env:     4090 공용, conda env vd, GPU 단계마다 GPU_LOCK flock, measure 는 다른 process 가 오면 양보 (exit 75), nice 10 (_cfg.sh)
#   시간·VRAM 추정 (B5·B9·B11 online 실측: 생성 ≈ 10 s/영상 + load 2 분, peak ≈ 11.3 GB; 정확 VJS T=8 batch 2 ≈ 58.6 s/영상, peak 9.2 GB):
#   생성 16 × 10 s + 2 분 ≈ 5 분, VJS 16 × 58.6 s ≈ 16 분 → GPU ≈ 0.35 h, peak ≈ 11 GB.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-생성 영상 VJS 측정·상하위 선별}"; TODO_TITLE="같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록"
TODO_CRITERION="예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}" B20_BUNDLE="${B20_BUNDLE:-vpfirst2}" B20_N_PROMPTS="${B20_N_PROMPTS:-2}"
export B20_N_SEEDS="${B20_N_SEEDS:-8}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-256}" B20_GEN_W="${B20_GEN_W:-448}" B20_GEN_T="${B20_GEN_T:-17}" B20_NFE="${B20_NFE:-20}"
export B20_JT="${B20_JT:-8}" B20_JSTRIDE="${B20_JSTRIDE:-2}"
export B20_GEN_BATCH="${B20_GEN_BATCH:-2}" B20_JBATCH="${B20_JBATCH:-2}" B20_TOPK="${B20_TOPK:-2}" B20_VJS_SIGN="${B20_VJS_SIGN:-1}"
source "$(wd_shell common/physical_aware/gen_rank_body.sh)" || exit 2
