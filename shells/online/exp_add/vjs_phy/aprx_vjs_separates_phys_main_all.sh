#!/bin/bash
# 근사 VJS Main 전체 (B6_main)
# B6_main: 근사 VJS Main 전체
# =====================================================================================================
# Exp: B6_main (online) `검증 실험` 근사 JEPA-SCORE (rSVD top-k) 로 IntPhys 2 Main 전체 (1,012 video, 253 scene) 의 타당·위반 방향
# 목적: guidance (A5) 에 쓸 근사 score 의 부호 — 타당 (Possible) 과 위반 (Impossible) 중 어느 쪽이 높은지 — 를 Main 전체에서 정하고,
#       위반 종류 (condition)·difficulty 별로 보고자 한다. 정확 score 는 쓰지 않음 (Spearman 없음).
# 판정 기준: 예 = 어떤 k 에서 B2 기준 (complete quartet scene 부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치). 보조 = 짝 부호 검정·종류별 표
# 선행: 없음 (목록은 b1_list 로 Main metadata 에서; LIMIT_SCENES=0)
# Run:     bash shells/online/exp_add/vjs_phy/aprx_vjs_separates_phys_main_all.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 잰 video 는 k 마다 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_add/vjs_phy/aprx_vjs_separates_phys_main_all.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 (online _cfg.sh 의 B6 기본값은 바꾸지 않고 이 파일에서만 덮어씀)   몸통: shells/others/physical_aware/aprx_vjs_body.sh (B6_EXACT=0)
#          k=3,8 · T=8 fps=4 center · batch 2 · p=2 q=1 seed 0. 4090 실측 (B6) k=8 1.5 s + k=3 0.85 s /video → 1,012 video ≈ 40 분.
# 결과:    workdir/_analysis/physical_aware/B6_main/ (B6_main_bytype.{csv,json}, B6_main.png, B6_pairs/k=<k>/, B6_approx/…)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
export B6_EXACT=0 LIMIT_SCENES="${LIMIT_SCENES:-0}" N_SCENES="${N_SCENES:-0}" N_VIDEOS="${N_VIDEOS:-0}" B6_EXTRA_B1="" B6_BS1_N=0
export B6_KS="${B6_MAIN_KS:-3,8}" B6_BATCH="${B6_MAIN_BATCH:-2}" B6_MAX_HOURS="${B6_MAIN_MAX_HOURS:-1.2}"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/aprx_vjs_body.sh)" || exit 2
