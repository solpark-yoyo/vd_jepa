#!/bin/bash
# 그룹별 VJS 측정 (B1)
# B1: 그룹별 VJS 측정
# =====================================================================================================
# Exp: B1 (offline) `실험 구축` 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline   (meeting 261105)
# 목적: JEPA Score 와 physical plausibility 를 비교할 data (IntPhys 2) 와 측정 도구 (V-JEPA 2 JEPA-SCORE) 를 마련하고자 한다.
# 판정 기준: 두 집합 (타당·위반) 모두 video 별 score 가 나옴
# 선행: 없음
# Run:     bash shells/offline/exp_add/vjs_phy/full_vjs_measurable_intphys.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 끝난 단위는 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_add/vjs_phy/full_vjs_measurable_intphys.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# 값:      shells/offline/physical_aware/_cfg.sh (환경변수로 덮어씀)   몸통: shells/others/physical_aware/full_vjs_measure_body.sh (online·offline 같음)
# 결과:    workdir/_analysis/physical_aware/B1/   요약 research_log/physical_aware/LOOP_RESULTS.md ([offline])
# Env:     image vd-jepa:h100 안, CUDA_VISIBLE_DEVICES=0. 기본 Main 전체 T=16 BATCH=4 NGPU=1 B1_MAX_HOURS=18 (GPU n 장: NGPU=n). 시험: SPLIT=Debug LIMIT_SCENES=2
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/full_vjs_measure_body.sh)" || exit 2
