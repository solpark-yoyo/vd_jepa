#!/bin/bash
# VJS 저VRAM 근사 (B26)
# =====================================================================================================
# Exp: B26 (online) `아이디어 설계` 정확 VJS 계산 (J 전체 → σ) 은 그대로 두고 정밀도 (bf16)·입력 해상도 (r×r)·jac chunk 만 바꾼 arm 이
#      B7 의 IntPhys 2 짝에서 정확 VJS 와 같은 짝 판정을 내리면서 peak VRAM·시간을 크게 줄이는가 (SLQ·Hutchinson·rSVD 는 쓰지 않음)
# 목적: VJEPA 경량화 = VRAM 을 적게 쓰는 VJS 근사 (reward·DB 를 큰 영상 수로 만들 때의 비용). B7 online 의 목록·정확 VJS·정확 시간을 읽기만.
#   arm (앞부터 우선순위): lv_bf16_r256_c8 (정밀도만), lv_fp32_r192_c8·lv_fp32_r128_c8 (해상도만), lv_bf16_r128_c8 (둘 다).
#   정확 (B7 online): 모델 입력 256×256 (processor), fp32, chunk 8, batch 1 → 55.9 s/video, peak 5.2 GB allocated (6.4 GB reserved).
#   (RoPE 격자는 해상도마다 set_grid 로 맞춤. B26_BATCH 는 B7 정확 timing 의 batch 와 같아야 비교됨 — 측정 전에 확인.)
# 판정 기준 (실행 전 미리 정함; arm 마다): 예 = 목록 전체가 있고, 짝 방향 (Possible − Impossible 부호) 의 정확과 일치율 ≥ 0.8,
#   peak VRAM (torch.cuda.max_memory_allocated) ≤ 0.5 × 정확, 시간 ≤ 0.5 × 정확 (같은 batch 1·같은 GPU 의 공통 video 평균). 목록이 빠지면 판단 불가.
#   B26.json verdict = 어떤 arm 이 예면 예. 함께 적음: 타당 안 Spearman, 경향 결론 같음, κ, 짝 diff Spearman.
# 선행: B7 (같은 MODE·SPLIT·T·FPS; workdir/_analysis/physical_aware/B7 또는 옛 workdir/online/physical_aware/B7, B26_B7_DIR 로 바꿈)
# Run:     bash shells/online/exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령, arm 마다 잰 video 는 건너뜀)
# 값:      아래 B26_* (SPLIT·T·FPS 는 _cfg.sh)   몸통: shells/others/physical_aware/lowvram_vjs_body.sh
# 결과:    workdir/_analysis/physical_aware/B26/{eval/{B26.json, B26_table.{csv,json}}, record/{B26_list_Main.csv, <arm>/{condition.json, scores.jsonl,
#          timing.csv (peak_vram_mib·compute_s·jacobian_s·svd_s)}, progress.json, stage_times.csv, log/B26.log}}
# Env:     4090 공용, conda env vd, GPU_LOCK flock, 다른 process 가 오면 양보 (exit 75), nice 10. 추정 (B7 online 40 video): 정확 55.9 s →
#   bf16 r256 ≈ 25–30 s, fp32 r192 ≈ 30 s, fp32 r128 ≈ 14 s, bf16 r128 ≈ 7 s (token 수·정밀도 비례 가정) → 40 × ≈ 80 s ≈ 55 분 + load → GPU ≈ 1 h, peak ≤ 5.2 GB. 시간 상한 1.2 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS 저VRAM 근사}"; TODO_TITLE="정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 IntPhys 2 짝에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하?"
TODO_CRITERION="arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (batch 1 = B7 online 과 같음, 같은 GPU, 공통 video 평균); 목록이 빠지면 판단 불가; verdict = 어떤 arm 이 예"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"   # ROOT·wd_shell (아래 기본값이 ROOT 를 씀)

export B26_ARMS="${B26_ARMS:-lv_bf16_r256_c8,lv_fp32_r192_c8,lv_fp32_r128_c8,lv_bf16_r128_c8}" B26_BATCH="${B26_BATCH:-1}" B26_MAX_HOURS="${B26_MAX_HOURS:-1.2}"
source "$(wd_shell common/physical_aware/lowvram_vjs_body.sh)" || exit 2
