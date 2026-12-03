#!/bin/bash
# WMReward 재현·VJS reward 교체 BoN 을 Wan2.2-TI2V-5B 공식 권장 생성 config 로 (2026-12-02 사용자: "BoN과 Data curation 전부 권장 config로 수정하자")
# =====================================================================================================
# Exp: vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh 와 같은 몸통·인자, 값만 다름. 같은 후보 4 개에서 arm 마다 하나를 골라 VideoPhy·VideoPhy-2 SA·PC.
# 설정: 704×1280×121 @24 fps, NFE 50, guidance 5.0 (gen.py wan 기본), UniPC flow_shift 5.0 (ckpt scheduler_config), Wan 기본 negative prompt (wan.NEG), batch 1.
#       VideoPhy 앞 50 prompt (vpfirst50 = 데이터 선별 CONFIG=official 과 같은 prompt) × 후보 4 (seed 0·1000·2000·3000) = 200 후보.
# arm: base (후보 0) · wmreward · voe · pc_oracle (VideoPhy PC 로 고른 상한). Full VJS·Top-k 는 일단 제외 (2026-12-02 사용자); 나중에 더하려면
#      B24_ARMS="base wmreward vjs voe pc_oracle aprx_top1 aprx_top2 aprx_top4" 로 같은 명령 (끝난 단계는 건너뜀).
# 판정 기준: 구축 = 고른 arm 모두의 선택·VideoPhy·VideoPhy-2·표가 모든 slot 에 있음 (vjs arm 이 없으면 몸통은 "부분" 으로 기록). 비교 = 이 config 의 base·WMReward 대비 짝 차 (표를 보고 보고).
# 선행: 없음
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_official_cfg.sh --gpus 2   (두 장: --gpus 2,3 --num_gpus 2)   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/bon_<arm>/res=704x1280x121/ncand=4/{results,eval,record}, 후보 묶음 _data/physical_aware/bon_cands/vpfirst50_seed0_704x1280x121_ncand4_stride1000/,
#          표 _tables/physical_aware/videophy/vpfirst50_seed0_704x1280x121/vjs_bon_matches_wmreward_bon_official_cfg/ncand4_stride1000/b24_table.{csv,json} (480×832×97 결과와 따로)
# Env:     A6000 48 GB, conda env vd. CPU_OFFLOAD 기본 1 (48 GB 에 모델을 다 올린 채 들어가는지 안 재 봄).
#          추정: 생성 575 s/후보 (Physics-IQ 의 같은 크기 I2V 실측), VJS 234 s/후보 (480×832×97 실측; 입력은 256 으로 줄임).
# =====================================================================================================
export TODO_NAME="${TODO_NAME:-WMReward 재현·VJS reward 교체 BoN (공식 권장 config)}"
export TODO_TITLE="${TODO_TITLE:-공식 권장 config (704×1280×121) 의 같은 후보 묶음 Best-of-4: 후보 0 · WMReward · VoE · PC oracle, VideoPhy·VideoPhy-2 SA·PC}"
export TODO_CRITERION="${TODO_CRITERION:-구축 = 고른 arm 모두의 선택·VideoPhy·VideoPhy-2·표가 모든 slot 에 있음; 비교 = 이 config 의 base·WMReward 대비 짝 차}"
export B24_BUNDLE="${B24_BUNDLE:-vpfirst50}" B24_N_PROMPTS="${B24_N_PROMPTS:-50}" B24_GEN_H="${B24_GEN_H:-704}" B24_GEN_W="${B24_GEN_W:-1280}" B24_GEN_T="${B24_GEN_T:-121}"
export B24_NFE="${B24_NFE:-50}" B24_GEN_BATCH="${B24_GEN_BATCH:-1}" B24_RES_KEY=1 CPU_OFFLOAD="${CPU_OFFLOAD:-1}"
export B24_ARMS="${B24_ARMS:-base wmreward voe pc_oracle}"
[[ " ${B24_ARMS} " == *" vjs "* || " ${B24_ARMS} " == *" aprx_top"* ]] || export B24_SKIP_VJS=1   # VJS 를 쓰는 arm 이 없으면 정확 VJS (후보당 약 234 s) 를 건너뜀
[[ "${B24_VP2:-1}" == 1 ]] || { echo "[official_cfg] VideoPhy-2 는 이 표의 필수 칸 (B24_VP2=1 만)" >&2; exit 2; }; export B24_VP2=1   # Codex official_cfg r1
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; B24_EXP_READY=$$
source "$(dirname "${BASH_SOURCE[0]}")/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh"
