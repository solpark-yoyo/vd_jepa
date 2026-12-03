#!/bin/bash
# 근사 VJS 타당성 (그룹별 20) (B7)
# =====================================================================================================
# Exp: B7 (online) `검증 실험` 근사 VJS 타당성 (그룹별 20) — 근사 VJS (rSVD top-k) 가 정확 VJS 의 두 기능을 지키는가
# 목적: 같은 video 에서 정확 VJS (1024 개 σ) 와 근사 VJS (k=3·8·16) 를 함께 재서, (1) 타당·위반 경향 (짝 비교 주 분석) 과
#       (2) 그룹 안 순서 (타당만·위반만·전체) 를 근사가 재현하는지 보고자 한다.
# 판정 기준 (실행 전 미리 정함, k 마다): "근사가 정확의 기능을 낸다" = 셋 모두
#   (a) 타당 그룹 안 Spearman (근사 대 정확) ≥ 0.8
#   (b) 짝 방향 (Possible − Impossible 의 부호) 의 근사·정확 일치율 ≥ 80 %
#   (c) 경향 결론 — 짝 부호 검정 p<0.05 여부와 평균 짝 diff 의 방향 — 이 정확과 같음
#   B7.json verdict = 어떤 k 가 셋을 모두 만족하면 예. 보조: Wilcoxon·AUROC·scene 부호 검정·Cohen κ·Kendall·top/bottom-5·scene 평균 뺀 잔차 Spearman
# 선행: 없음 (목록은 b1_list 로 metadata 에서; 정확 score 는 여기서 잼, 같은 조건의 기존 측정은 복사)
# Run:     bash shells/online/exp_add/vjs_phy/aprx_vjs_matches_full_vjs.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, 잰 video 는 정확·근사 k 마다 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_add/vjs_phy/aprx_vjs_matches_full_vjs.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 (online _cfg.sh 의 B6 기본값은 바꾸지 않고 이 파일에서만 덮어씀)   몸통: shells/others/physical_aware/aprx_vjs_body.sh (B6_EXACT=measure)
# 결과:    workdir/_analysis/physical_aware/B7/ (B7.json, B7_trend.csv, B7_order.csv, B7_table.json, B7.png, B7_pairdiff.png,
#          exact/, B6_approx/, B6_pairs/, B6_list_Main.csv, log/B7.log)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
# 값 (online, 4090): Main 에서 condition 층화 10 scene (b1_list --n_scenes 10 --seed 0) = 20 짝 = 40 video (타당 20·위반 20, complete quartet).
#   정확: measure T=8 fps=4 center batch 2 (video 당 ~58 s); B1 online·online_n10 의 같은 조건 score 는 복사 (그 폴더는 읽기만) → 30 video 만 잼 (~30 분).
#   근사: k=3,8,16 · p=2 · q=1 · seed 0 · eps_fd 1e-3 · batch 2 (~5 s/video 합). 시간 상한 B7_MAX_HOURS=1.2 (단계마다), GPU 는 GPU_LOCK flock.
export B6_EXACT=measure LIMIT_SCENES=0 N_VIDEOS=0 N_SCENES="${B7_N_SCENES:-10}" SCENE_SEED="${B7_SCENE_SEED:-0}" B6_EXTRA_B1="" B6_BS1_N=0
export B6_KS="${B7_KS:-3,8,16}" B6_BATCH="${B7_BATCH:-2}" BATCH="${B7_BATCH:-2}" B6_MAX_HOURS="${B7_MAX_HOURS:-1.2}" T="${T:-8}" FPS="${FPS:-4}"
export B6_EXACT_FROM="${B7_EXACT_FROM-workdir/_analysis/physical_aware/B1/B1_scores/Main_T=8_fps=4 workdir/_analysis/physical_aware/B1_n10/B1_scores/Main_T=8_fps=4}"
export B6_TITLE="근사 VJS 가 정확 VJS 의 경향 (타당·위반) 과 그룹 안 순서를 재현하는가 (그룹별 같은 video)"
export B6_CRITERION="k 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 검정 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음; verdict = 어떤 k 가 예"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/aprx_vjs_body.sh)" || exit 2
