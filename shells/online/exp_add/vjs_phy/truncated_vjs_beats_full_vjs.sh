#!/bin/bash
# leading singular value 로 자른 truncated VJS 가 full VJS 보다 물리 타당성을 더 잘 설명하는가 (261201 meeting TODO "[vd_jepa: main] leading sgv")
# =====================================================================================================
# 실험 목표: "Leading sgv 로 구한 truncated VJS 가 오히려 full VJS 보다 physical plausibility 를 더 잘 설명한다" 를 통계적으로 (p < 0.05) 명시적으로 보인다.
# 주장 (미리 정함): top-k (k = 1,2,4,8,16) truncated VJS 가 full VJS 보다 물리 타당성과 더 강하게 맞는다.
# Datasets:  OpenVid 100 (jepa_sample), IntPhys 2 (장면마다 하나 100 · 장면 100 × Possible·Impossible 짝), 생성 DB (TV_GEN_* 로 경로를 줄 때만)
# 방법:      저장한 singular value 로 Top-k (CPU, jepa_score.sv_trunc) —> 비교 A: Spearman ρ(점수, PC), Δρ_k 의 paired (장면 cluster) bootstrap 95 % CI·단측 p
#            + Williams t (Steiger 1980), k 5 개 Holm —> 비교 B (IntPhys 2 짝): 짝 정답률, 짝 부호 뒤집기 순열 (동점 없으면 McNemar exact), DeLong ΔAUROC, Holm
#            —> why: 상위 k 에너지 비율 대 PC, WMReward 와의 상관, 움직임 통제 partial ρ —> k 는 ${TV_SELECT_DB} 에서만 고르고 다른 DB 로 검정 (+ 모든 k Holm)
# 판정 기준: 표를 보고 사용자가 (참고: DB 마다 Top-k Δρ > 0 이고 k 5 개 Holm p < 0.05 (sig_holm_boot0), 또는 ${TV_SELECT_DB} 에서 고른 k 하나의
#            보정 없는 p_boot0 (centered cluster bootstrap) < 0.05 — k 를 고르는 데 안 쓴 DB 에서만 (sig_sel_boot0); IntPhys 2 짝 순열 Holm p < 0.05 (sig_holm_pair))
# 선행:      입력 실험 (GPU) 이 끝나 있어야 함 — 아래 Env. 없으면 "입력 없음" 으로 멈춤 (exit 3)
# 결과:      workdir/_analysis/physical_aware/truncated_vjs_beats_full_vjs/{results/truncated_vjs_beats_full_vjs.{csv,json}, eval/<db>/, record/<db>/}
# Run:       bash shells/online/exp_add/vjs_phy/truncated_vjs_beats_full_vjs.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령)
#            생성 DB 더하기: TV_GEN_SCORES=<measure out (sv/ 포함)> TV_GEN_VIDEOPHY=<videophy_per_video.csv> [TV_GEN_LIST TV_GEN_WMREWARD TV_GEN_MOTION TV_GEN_VIDEOS] bash …
#              ("Full VJS vs PC correlation" thread 의 DB100 이면 R=workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100:
#               TV_GEN_SCORES=$R/record/gen/vjs TV_GEN_VIDEOPHY=$R/eval/gen/videophy/videophy_per_video.csv TV_GEN_LIST=$R/record/gen/list.csv
#               TV_GEN_WMREWARD=$R/record/gen/wmreward/scores.jsonl TV_GEN_VIDEOS=$R/record/gen/clips
#               TV_GEN_CLIPS_MANIFEST=$R/record/gen/clips/clips.json TV_GEN_VIDEOPHY_FP=$R/record/gen/videophy/videophy_fingerprint.json
#               TV_GEN_VIDEO_SHA=$R/record/gen/video_sha.json TV_GEN_VIDEOPHY_RECORD=$R/record/gen/videophy/videophy_pc.csv — 넷 다 필수)
#            PC 구간 검사: 입력의 record/<ds>/clips/clips.json 이 VJS 구간과 같아야 함 (짧은 구간이면 멈춤, TV_EXCLUDE_SHORT=1 이면 그 영상·짝 장면을 빼고; 생성 DB 는 TV_GEN_CLIPS_MANIFEST)
#            WMReward (why 2) 는 TV_WM_KEY 실험 (기본 topk_vjs_and_wmreward_track_pc_db100) 의 record/<db>/wmreward/scores.jsonl 이 있으면 씀 (TV_WM_KEY= 로 끔)
# Env:       online A6000 (CPU 만; GPU 안 씀). 입력 실험: GPU=2 bash shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh · GPU=2 bash …/leading_sgv_intphys2_pairs.sh
#            알려진 한계 (2026-11-27, closed server thread 로 넘김): ① VideoPhy 공식 출력 (record) 과 지문이 같은 평가 실행인지 실행 ID 로 묶지 않음
#            (지문의 영상 폴더·PC 값으로만 대조; physbench/videophy_eval.py), ② VJS 측정 당시 원본 sha 가 측정 줄에 없음 (fp 단계 video_sha.json 으로 대조; jepa_score/measure.py).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-truncated VJS 대 full VJS}"; TODO_TITLE="leading sgv 로 자른 truncated VJS 가 full VJS 보다 물리 타당성 (PC · IntPhys 2 label) 과 더 맞는가"
TODO_CRITERION="표로 판단: 고르는 데 안 쓴 DB 에서 Δρ_k > 0 Holm p < 0.05 (또는 고른 k 의 p_boot0 < 0.05), IntPhys 2 짝 순열 Holm p < 0.05 (sig_holm_pair)"
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
export GPU_WAIT=0 YIELD_GPU=0 GPU_N=0   # CPU 만 (GPU 시간 0 으로 기록; Codex r4)
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export TV_LS_KEY="${TV_LS_KEY:-leading_sgv_orders_like_pc_a6000_n100}" TV_PAIRS_KEY="${TV_PAIRS_KEY:-leading_sgv_intphys2_pairs}" TV_DBS="${TV_DBS:-openvid intphys2 intphys2_pairs}" TV_WM_KEY="${TV_WM_KEY-topk_vjs_and_wmreward_track_pc_db100}"
export TV_KS="${TV_KS:-1,2,4,8,16}" TV_N_BOOT="${TV_N_BOOT:-10000}" TV_SEED="${TV_SEED:-0}" TV_BOOT_BATCH="${TV_BOOT_BATCH:-1000}" TV_SELECT_DB="${TV_SELECT_DB:-openvid}"
export TV_MOTION_BATCH="${TV_MOTION_BATCH:-8}" TV_EXPECT_N="${TV_EXPECT_N:-100}" TV_EXPECT_PAIRS="${TV_EXPECT_PAIRS:-100}" TV_GEN_EXPECT_N="${TV_GEN_EXPECT_N:-100}"   # 목록의 실제 표본 수 검증 (0 = 안 함)
# 입력 실험의 record/condition.txt 에 있어야 하는 설정 (낱말 단위; 다르면 "입력 설정이 다름" 으로 멈춤; Codex r1). 빈 값이면 검사 안 함.
export TV_LS_NEED="${TV_LS_NEED-n=100 seed=0 T=16 fps=4 openvid_pool=jepa_sample intphys2_one_per_scene=1}" TV_PAIRS_NEED="${TV_PAIRS_NEED-n=100 seed=0 T=16 fps=4 intphys2_pairs=1}"
source "$(wd_shell common/physical_aware/truncated_vjs_body.sh)" || exit 2
