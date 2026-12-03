#!/bin/bash
# WMReward baseline (BoN) (B13)
# =====================================================================================================
# Exp: B13 (offline) `baseline 실험` WMReward (CVPR 2026, arXiv 2601.10553; github facebookresearch/WMReward) 의 V-JEPA 2 surprise Best-of-N 을
#      B9 평가 틀 (같은 VideoPhy prompt × slot seed, 같은 생성 설정, 바탕 Wan2.2-TI2V-5B LoRA 없음) 에서 arm 하나 (B13_ARM, 기본 wmreward_bon) 로 만듦
# 목적: proxy 검증 파이프라인 4 단계의 비교 대상 추가 (재학습 없는 inference-time 물리 정렬 baseline). VJS loss arm − wmreward_bon 을 b9_table 로.
# 판정 기준: 예 = slot 모두 후보 N 개의 surprise 가 유한하고 선택·VideoPhy·VideoPhy-2·정확 VJS·b5 지표가 끝남 (baseline arm 생성; 비교 판정은 b9_table).
# 선행: B9 (<cond>/record/cond.txt 의 평가 틀을 읽음; 표는 B9 의 다른 arm 들 정확 VJS 가 끝나야)
# Run:     bash shells/offline/exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 video·점수는 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 B13_* (환경변수로 덮어씀)   몸통: shells/others/physical_aware/ (옛 shells/others/physical_aware/) wmreward_bon_body.sh (online·offline 같음)
# 결과:    workdir/<바탕>/wmreward/ncand=<N>/{results,eval/physical_aware/*,record}/<setting>/ (setting = B9 _cfg 값의 평가 틀),
#          표 workdir/<바탕>/_tables/physical_aware/videophy/<setting>/B13/<tag>/, 판정 workdir/<바탕>/_runs/physical_aware/B13/eval/B13.json, log …/B13/record/log/B13.log
# Env:     H100 offline: 지금은 DRY_RUN 만 (B9 offline cond 가 생기면 B13_COND=<그 폴더 이름>)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-WMReward baseline (BoN)}"   # _todo.sh 의 이름 표에 없음 (B 실행 중이라 고치지 않음) → 여기서
TODO_TITLE="WMReward V-JEPA 2 surprise Best-of-N arm (B9 평가 틀, 재학습 없음)"
TODO_CRITERION="예 = slot 모두 후보 N 개 surprise 유한, 선택·VideoPhy·VideoPhy-2·정확 VJS·b5 지표 완료 (비교 판정은 b9_table, 기준 videorepa)"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
# B13_* 값: shells/offline/physical_aware/_cfg.sh 의 B13 절
export B13_WAIT_FOR="${B13_WAIT_FOR-}" B13_WAIT_SEC="${B13_WAIT_SEC:-300}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"          # wd_shell: 몸통 자리 (shells/common/… 또는 shells/others/…)
source "$(wd_shell common/physical_aware/wmreward_bon_body.sh)" || exit 2
