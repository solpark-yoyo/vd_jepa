#!/bin/bash
# VJS 미분 LoRA (DRaFT) (B3b)
# B3b: VJS 미분 LoRA (DRaFT)
# =====================================================================================================
# Exp: B3b (offline) `아이디어 설계` JEPA-SCORE 를 미분 가능한 loss 로 LoRA 에 직접 역전파 (DRaFT K=1, js_gd 근사 gradient; B3 와 비교)
# 목적: VJEPA score 를 reward 가 아니라 loss 로 직접 써서 (gradient) LoRA fine-tuning 이 되는지, B3 (reward-weighted) 와 차이가 있는지 보고자 한다.
# 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
# 선행: B2 (예; 시험은 FORCE=1). before video·score 는 B3/gen_before 를 같이 씀 (없으면 만듦)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_draft_lora_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_draft_lora_improves_phys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 몸통:    shells/others/physical_aware/vjs_draft_lora_body.sh   code: utils_local/jepa_reward/{draft,jepa_grad}.py
# 결과:    workdir/_analysis/physical_aware/B3b/
# Env:     H100 80GB 1 장: DRaFT 200 step, k=8, offload 끔 (4090 측정: gradient 부분 peak 10.9 GB + transformer·LoRA backward 10.0 GB → 80 GB 안에 같이 둠; step 당 약 5–8 s 추정 → 200 step 20–30 분). 생성·JEPA 값은 _cfg.sh 의 B3 값
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_draft_lora_body.sh)" || exit 2
