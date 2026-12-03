#!/bin/bash
# 근사 VJS 개선 (B10)
# B10: 근사 VJS 개선
# =====================================================================================================
# Exp: B10 (online) `검증 실험` js_gd 근사 (rSVD top-k) 의 k·p·q·eps_fd 를 바꾸면 B7 기준을 넘는가 (+ scene 정규화, 정확 top-k 기준선)
# 목적: B7 에서 근사 (k=3·8·16, q 1, eps_fd 1e-3) 는 scene 사이 순서만 따르고 짝 방향·경향을 놓쳤다. 같은 video 에서 js_gd 의
#       근사 방법 그대로 (past_prj/js_gd/jepa_flow/jepa_flow_8/latent_sdxl.py compute_jepa_gradient: k 3 p 2 q 2 eps_fd 1e-4 기본)
#       k·q 를 바꾼 arm 들이 정확 VJS 의 경향·그룹 안 순서를 재현하는지, scene 안 상대값 (scene 평균 뺌) 으로 보면 나아지는지,
#       그리고 정확 top-k 기준선 (정확 σ 의 위 k 개 합 = rSVD 가 완벽할 때의 값; 순위 지표의 상한은 아님) 이 k 몇에서 기준을 넘는지 보고자 한다.
# 판정 기준 (실행 전 미리 정함, B7 과 같음; arm 마다): 셋 모두
#   (a) 타당 그룹 안 Spearman (근사 대 정확) ≥ 0.8
#   (b) 짝 방향 (Possible − Impossible 부호) 의 근사·정확 일치율 ≥ 80 %
#   (c) 경향 결론 — 짝 부호 검정 p<0.05 여부와 평균 짝 diff 방향 — 이 정확과 같음
#   짝 방향은 목록의 모든 짝을 부호 −1/0/+1 로 비교 (분모 = 짝 수). 정확·arm 이 목록의 모든 video·짝에 유한 score 가 없으면 그 arm 은 판단 불가.
#   B10.json verdict = 어떤 arm 이 셋을 만족하면 예, 아니면 판단 불가 arm 이 있으면 판단 불가, 아니면 아니오.
#   함께 적음 (판정 밖): scene 정규화 판정 ((a) 대신 scene 평균 뺀 타당 안 Spearman ≥ 0.8; (b)(c) 는 scene 평균과 무관), 짝 diff Spearman,
#   scene 평균 뺀·표준화 Spearman (타당·위반·전체), video 당 시간·peak VRAM (+ gradient 시간), 정확 top-k 기준선 표, B7 근사 k=3 줄.
# 선행: B7 (같은 MODE·SPLIT·T·FPS 의 목록·정확 VJS·σ; 읽기만, 다시 재지 않음)
# Run:     bash shells/online/exp_add/vjs_phy/tuned_aprx_vjs_matches_full_vjs.sh        (ROOT 에서; 끊기면 같은 명령으로 이어서, arm 마다 잰 video 는 건너뜀)
# Detach:  DETACH=1 bash shells/online/exp_add/vjs_phy/tuned_aprx_vjs_matches_full_vjs.sh   Dry-run: DRY_RUN=1 …
# 값:      아래 (B10_ARMS 로 arm·순서를 바꿈)   몸통: shells/others/physical_aware/aprx_vjs_tuning_body.sh
# 결과:    workdir/_analysis/physical_aware/B10/{results/, eval/{B10.json, B10_table.{csv,json}, B10_oracle_topk.{csv,png}, B10.png, B10_pairdiff.png,
#          B10_hist*.png}, record/{B10_list_Main.csv, progress.json, <arm>/{scores.jsonl, timing.csv, grad_timing.csv, condition.json}, log/B10.log}}
# Env:     4090 공용, conda env vd, GPU_LOCK flock, gpu_wait + 다른 process 가 오면 양보 (exit 75), nice 10 (_cfg.sh)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_TITLE="js_gd 근사 (rSVD top-k) 의 k·p·q 를 바꾸면 정확 VJS 의 경향·그룹 안 순서를 재현하는가 (같은 B7 video)"
TODO_CRITERION="arm 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음 (짝 방향 = 모든 짝 부호 −1/0/+1); 목록의 video·짝이 빠진 arm 은 판단 불가; verdict = 어떤 arm 이 예"
# 값 (online, RTX 4090 공용, conda env vd): B7 online 과 같은 40 video (10 scene, 20 짝, T=8 fps=4 center; 목록·정확 VJS·σ 는 B7 것을 읽기만).
#   arm (js_gd 범위, 이 순서 = 우선순위): js_gd 기본 k3 p2 q2 eps_fd 1e-4 → k9 q2 (js_gd flow 기본) → k3 q4 → k16 q2 → k32 q2 → k64 q2.
#   + 비교 줄 b7_k3_q1_eps1e-3 (B7 의 근사 k=3 score 를 그대로 읽음, 다시 안 잼), 정확 top-k 기준선 (CPU).
#   시간 추정 (B7 실측 batch 2: k=3·8·16 (q 1) = 0.98·1.68·2.83 s/video → s ≈ 0.27 + 0.0356 × 호출 수, 호출 수 = 2(k+p)(1+q)):
#     k3q2 1.3 s · k9q2 2.6 s · k3q4 2.1 s · k16q2 4.1 s · k32q2 7.5 s · k64q2 14.4 s = 32 s/video × 40 ≈ 21 분
#     + gradient 시간 (B10_GRAD_N=2: arm 마다 앞 2 video 의 rsvd_topk_grad, 합 약 2 분) + model 적재 → 약 25 분 (1 GPU h 안).
#   VRAM: B7 근사 k≤16 은 6.4–6.6 GB; k64 는 JᵀQ (2×66×1.57 M float32 ≈ 0.8 GB) 가 더해져 약 8 GB 추정. 시간 상한 B10_MAX_HOURS=1.
export B10_ARMS="${B10_ARMS:-js_k3_p2_q2_fd1e-4,js_k9_p2_q2_fd1e-4,js_k3_p2_q4_fd1e-4,js_k16_p2_q2_fd1e-4,js_k32_p2_q2_fd1e-4,js_k64_p2_q2_fd1e-4}"
export B10_BATCH="${B10_BATCH:-2}" B10_SEED="${B10_SEED:-0}" B10_GRAD_N="${B10_GRAD_N:-2}" B10_MAX_HOURS="${B10_MAX_HOURS:-1}" B10_B7_KS="${B10_B7_KS:-3}"
export T="${T:-8}" FPS="${FPS:-4}"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/aprx_vjs_tuning_body.sh)" || exit 2
