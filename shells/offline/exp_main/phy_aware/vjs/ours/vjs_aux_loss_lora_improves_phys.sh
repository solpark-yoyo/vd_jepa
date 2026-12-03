#!/bin/bash
# VJS 보조 loss LoRA (base + λ·VJS) (B3c)
# B3c: VJS 보조 loss LoRA (base + λ·VJS)
# =====================================================================================================
# Exp: B3c (offline) `아이디어 설계` L = L_base + λ·L_vjs (주제 A 의 PGML·LPMC 와 같은 꼴, VJS 를 x̂0 의 보조 loss 로)
# 목적: VJS 를 보조 loss 로 더해 (λ = grad-norm 비율) 원래 분포를 지키면서 VJS 를 올릴 수 있는지 보고자 한다 (B3: reward 가중, B3b: VJS 만 미분 과 비교).
# 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 정확 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
# 선행: B2 (예; 시험은 FORCE=1). before video·score 는 B3/gen_before 를 같이 씀 (없으면 만듦)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_aux_loss_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_aux_loss_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 몸통:    shells/others/physical_aware/vjs_aux_loss_lora_body.sh   code: utils_local/jepa_reward/{aux_data,aux,jepa_grad,plot_loss}.py
# 결과:    workdir/_analysis/physical_aware/B3c/   학습 latent: datasets/physical_aware/aux_latents/
# Env:     H100 80GB 1 장: 학습 clip 20 개 전부, 200 step, k=8, offload 끔. 학습 clip 길이·VJS frame 조건은 AUX_T·AUX_JT·AUX_JSTRIDE (기본 = GEN_T·JT·JSTRIDE; 4 fps 로 맞추려면 GEN_T=97 JT=16 JSTRIDE=6)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_aux_loss_lora_body.sh)" || exit 2
