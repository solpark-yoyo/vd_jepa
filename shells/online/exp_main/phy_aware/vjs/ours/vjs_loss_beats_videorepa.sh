#!/bin/bash
# LoRA loss 비교 (B9)
# =====================================================================================================
# Exp: B9 (online) `검증 실험` 같은 data·step·seed 로 loss 만 바꾼 LoRA arm 을 같은 prompt·seed 로 생성해 VD 물리 타당성 평가기 (B8) 로 비교
# 목적: proxy 검증 파이프라인 3·4 단계. arm = baseline (학습 없음) · base (flow matching 만) · videorepa (VideoREPA TRD, baseline 방법) ·
#       aprx_vjs_loss (L_base + λ·(−근사 VJS)) · vjs_rw (B3 꼴 VJS 가중 FM, 학습 clip 정확 VJS) · vjs_rw_contrastive (B4 꼴) · vjs_draft (B3b 꼴 −S_k 만). VideoPhy SA·PC, VideoPhy-2, 정확 VJS, 움직임 (u_mag) 을 arm 표로 + videorepa (판정 기준)·base·baseline 대비 짝 검정.
# 판정 기준 (사용자 규칙 2026-11-17: SOTA baseline VideoREPA 를 이겨야 함): VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 마다
#           arm − videorepa 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 검정 p<0.05) 이고 SA 원점수 짝 차이 평균 ≥ 0,
#           u_mag 회귀 보정 PC 효과 > 0 (u_mag 양쪽 유효한 짝만). 통계는 PC·SA 둘 다 유효한 공통 짝 (교집합) 에서; 그 짝 < 6 이거나 회귀 보정 불가 (u_mag 유효 짝 < 6 등) 면 판단 불가 (결측은 0 이 아님).
#           전체 예 = 그중 하나라도 예 (예 없고 판단 불가 있으면 판단 불가). − base·− baseline 판정과 VideoPhy-2·LPMC·PGML·CLIP 짝 차이는 2 차 줄 (판정 밖).
#           SA·PC 정의 = 짝 검정·판정은 video 별 원점수, arm 요약은 원점수 평균 + ≥0.5 비율 (VideoREPA 표) — b9_table.DEFINITION, B9_table.json "definition"
# 선행: 없음 (학습 clip latent 는 B3c 와 같은 폴더를 같이 씀, 없으면 만듦)
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 step·video 는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh   Dry-run: DRY_RUN=1 …
# 값:      shells/online/physical_aware/_cfg.sh (B9_*)   몸통: shells/others/physical_aware/ (옛 shells/others/physical_aware/) lora_loss_arms_body.sh (online·offline 같음)
# 결과:    arm 마다 workdir/<바탕>/<method>/res=…/…/seed=S/{results,eval/physical_aware/{videophy,videophy2,pgml_metrics},record}/<setting>/
#          (baseline = workdir/<바탕>/baseline/…), 표 workdir/<바탕>/_tables/physical_aware/videophy/<setting>/B9/<tag>/,
#          판정 workdir/<바탕>/_runs/physical_aware/B9/eval/B9.json, log …/B9/record/log/B9.log (규칙: shells/others/_paths.sh, others/physical_aware/_lora_loss_arms_dirs.sh)
#          LoRA ckpt/lora_ckpt/ours/<바탕>/<loss>/B9/<hp>/seed=S/, VideoREPA ckpt/lora_ckpt/baselines/videorepa/<바탕>/B9/<hp>/seed=S/
# Env:     4090 공용, conda env vd, GPU_LOCK flock. 값은 _cfg.sh B9 절 (학습 clip 2 · 3 step/arm; 평가 VideoPhy prompt 8 × seed 1; arm 7; 256×448×17, NFE 20). B9_STOP_AFTER=n = 학습 n step 뒤 멈춤, B9_SKIP_METRICS=1 = b5 지표·표 건너뜀, B9_CLIP_MODEL = PGML 식 CLIP
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_TITLE="loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag)"
TODO_CRITERION="예 = VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 arm − videorepa (SOTA baseline VideoREPA, 같은 data·step·seed·평가) 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 그 arm 판단 불가); − base·− baseline 은 2 차 줄"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"          # wd_shell: 몸통 자리 (shells/common/… 또는 shells/others/…)
source "$(wd_shell common/physical_aware/lora_loss_arms_body.sh)" || exit 2
