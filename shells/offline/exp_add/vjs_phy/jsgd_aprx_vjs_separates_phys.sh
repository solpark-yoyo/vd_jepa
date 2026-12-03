#!/bin/bash
# 근사 VJS (js_gd 판) 구분 확인 (B6_jsgd)
# B6_jsgd: 근사 VJS Main 전체 (js_gd 기준 config)
# =====================================================================================================
# Exp: B6_jsgd (offline) `검증 실험` B6_main 과 같은 IntPhys 2 Main 전체 (1,012 video) 를 js_gd 원본 기본값으로 다시 잼
# 목적: B6_main·B7 의 근사 (k=3·8, q=1, eps_fd 1e-3) 대신 js_gd (past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py compute_jepa_gradient)
#       기본값 k=3 · p=2 · q=2 · eps_fd 1e-4 로 근사 VJS 가 타당·위반을 가르는지 본다 (사용자 요청 2026-11-17).
# 판정 기준: B6_main 과 같음 — 예 = complete quartet scene 부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치. 보조 = 짝 부호 검정·종류별 표
# 선행: 없음 (목록은 b1_list 로 Main metadata 에서)
# Run:     bash shells/offline/exp_add/vjs_phy/jsgd_aprx_vjs_separates_phys.sh   (ROOT 에서; 끊기면 같은 명령으로 이어서, 잰 video 는 건너뜀)
# Detach:  DETACH=1 bash shells/offline/exp_add/vjs_phy/jsgd_aprx_vjs_separates_phys.sh   Dry-run: DRY_RUN=1 …
# 값:      이 파일에서만 덮어씀 (_cfg.sh 의 B6 기본값은 그대로). H100 80GB, offline B1 과 같은 T=16 목록 (B6 offline 과 같음). DRY_RUN 만 확인.
# 결과:    workdir/_analysis/physical_aware/B6_jsgd/ (B6_main 과 같은 구성)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="근사 VJS Main 전체 (js_gd 기준 config)"
export B6_EXACT=0 LIMIT_SCENES="${LIMIT_SCENES:-0}" N_SCENES="${N_SCENES:-0}" N_VIDEOS="${N_VIDEOS:-0}" B6_EXTRA_B1="" B6_BS1_N=0
export B6_KS="${B6_JSGD_KS:-3}" B6_P=2 B6_Q=2 B6_EPS_FD=1e-4 B6_SEED=0 B6_BATCH="${B6_JSGD_BATCH:-4}" B6_MAX_HOURS="${B6_JSGD_MAX_HOURS:-4}"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/aprx_vjs_body.sh)" || exit 2
