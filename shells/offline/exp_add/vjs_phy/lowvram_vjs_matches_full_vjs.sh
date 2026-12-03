#!/bin/bash
# VJS 저VRAM 근사 (B26)
# =====================================================================================================
# Exp: B26 (offline, H100) `아이디어 설계` 정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 offline 짝 (IntPhys 2, T=16) 에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하? — online 과 같은 code
# 목적: 큰 영상 수 (B20 offline 1,000 영상, B24 후보) 에 VJS 를 쓸 때의 비용 줄이기. B7 offline 의 목록·정확 VJS·시간을 읽기만.
# 판정 기준 (실행 전 미리 정함, online 과 같음): arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (B7 정확과 같은 batch = B26_BATCH, 같은 GPU 공통 video 평균).
# 선행: B7 offline (같은 SPLIT·T·FPS)
# Run:     bash shells/offline/exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh   (H100 image 안)   Dry-run: DRY_RUN=1 …  (4090 에서는 DRY_RUN·bash -n 만)
# 값:      아래 B26_*   몸통: shells/others/physical_aware/lowvram_vjs_body.sh
# 결과:    workdir/_analysis/physical_aware/B26/{eval, record/<arm>/{scores.jsonl, timing.csv}} (online 과 같은 꼴; 서버가 다름)
# Env:     H100 80 GB, image vd-jepa:h100, GPU 혼자. B26_BATCH = _cfg.sh 의 BATCH (B7 offline 정확과 같은 batch 여야 시간·VRAM 비교). 시간 상한 B26_MAX_HOURS.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS 저VRAM 근사}"; TODO_TITLE="정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 IntPhys 2 짝에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하?"
TODO_CRITERION="arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (B7 과 같은 batch, 같은 GPU, 공통 video 평균); 목록이 빠지면 판단 불가; verdict = 어떤 arm 이 예"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)

export B26_ARMS="${B26_ARMS:-lv_bf16_r256_c8,lv_fp32_r192_c8,lv_fp32_r128_c8,lv_bf16_r128_c8}" B26_BATCH="${B26_BATCH:-${BATCH}}" B26_MAX_HOURS="${B26_MAX_HOURS:-24}"
source "$(wd_shell common/physical_aware/lowvram_vjs_body.sh)" || exit 2
