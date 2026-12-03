#!/bin/bash
# 근사 VJS 구분 확인 (B6)
# B6: 근사 VJS 구분 확인
# =====================================================================================================
# Exp: B6 (offline) `검증 실험` 근사 JEPA-SCORE (js_gd jepa-guidance 의 rSVD top-k) 가 물리 타당·위반을 가르는가
# 목적: guidance 에 쓰는 싼 근사 S_k = Σ_{i≤k} log σ_i 가 IntPhys 2 에서 타당·위반을 가르는지, 정확 JEPA-SCORE (B1, 1024 개 σ) 와
#       얼마나 가까운지 (Spearman), 얼마나 싼지 (video 당 시간·peak VRAM) 보고자 한다.
# 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족. 보조 = Spearman·시간·VRAM
# 선행: offline B1 (같은 SPLIT·T·FPS 의 목록·score; 판정은 묻지 않음)
# Run:     bash shells/offline/exp_add/vjs_phy/aprx_vjs_separates_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 잰 video 는 k 마다 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_add/vjs_phy/aprx_vjs_separates_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      shells/offline/physical_aware/_cfg.sh 의 B6 절 (환경변수로 덮어씀)   몸통: shells/others/physical_aware/aprx_vjs_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B6/ (B6_table.{csv,json}, B6.png)   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     B6_KS B6_P B6_Q B6_SEED B6_EPS_FD B6_BATCH B6_MAX_HOURS B6_EXTRA_B1 (더 쓸 B1 폴더, 공백 구분)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/aprx_vjs_body.sh)" || exit 2
