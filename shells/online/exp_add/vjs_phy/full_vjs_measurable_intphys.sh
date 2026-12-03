#!/bin/bash
# 그룹별 VJS 측정 (B1)
# B1: 그룹별 VJS 측정
# =====================================================================================================
# Exp: B1 (online) `실험 구축` 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline   (meeting 261105)
# 목적: JEPA Score 와 physical plausibility 를 비교할 data (IntPhys 2) 와 측정 도구 (V-JEPA 2 JEPA-SCORE) 를 마련하고자 한다.
# 판정 기준: 두 집합 (타당·위반) 모두 video 별 score 가 나옴
# 선행: 없음
# Run:     bash shells/online/exp_add/vjs_phy/full_vjs_measurable_intphys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 단위는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_add/vjs_phy/full_vjs_measurable_intphys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 값:      shells/online/physical_aware/_cfg.sh (환경변수로 덮어씀)   몸통: shells/others/physical_aware/full_vjs_measure_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B1/   요약 research_log/physical_aware/LOOP_RESULTS.md ([online])
# Env:     기본 SPLIT=Main LIMIT_SCENES=2 (8 video) T=8 BATCH=2, conda env vd. 더 크게: LIMIT_SCENES=0 N_VIDEOS=10 SCENE_SEED=0 (5 짝)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/full_vjs_measure_body.sh)" || exit 2
