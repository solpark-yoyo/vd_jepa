#!/bin/bash
# 그룹별 점수 구분 확인 (B2)
# B2: 그룹별 점수 구분 확인
# =====================================================================================================
# Exp: B2 (offline) `검증 실험` JEPA Score 가 physical plausibility 와 대응하는가
# 목적: JEPA Score 가 물리적 타당성을 반영하는 양인지 확인하고자 한다 (+ 짝 차이 표·짝 검정·그림).
# 판정 기준: 예 = 부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치 (complete quartet scene 기준; 0 개면 판단 불가 exit 6)
# 선행: offline B1 (예), 같은 SPLIT·T·FPS 측정이 끝나 있어야 함
# Run:     bash shells/offline/exp_add/vjs_phy/full_vjs_separates_phys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 단위는 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_add/vjs_phy/full_vjs_separates_phys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 값:      shells/offline/physical_aware/_cfg.sh (환경변수로 덮어씀)   몸통: shells/others/physical_aware/full_vjs_separate_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B2/   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     CPU. T 는 offline B1 과 같게 (기본 16)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/full_vjs_separate_body.sh)" || exit 2
