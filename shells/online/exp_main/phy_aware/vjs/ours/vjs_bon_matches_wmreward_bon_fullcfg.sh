#!/bin/bash
# WMReward 재현·VJS reward 교체 (B24) — online A6000, offline 본 config
# =====================================================================================================
# Exp: B24 (online A6000, 본 config) WMReward (arXiv 2601.10553) Best-of-N 을 Wan2.2-TI2V-5B 에서 재현 + 같은 후보 묶음에서 reward 만 정확 VJS 로 바꾼 arm
#      (arm: base = 후보 0 · wmreward = argmin surprise · vjs = argmax VJS). vjs_bon_matches_wmreward_bon.sh 와 같은 몸통, 값만 offline 본 config.
# 설정: prompts_vp10.txt 10 × slot 4 × 후보 4 = 160 후보, 480×832×97, NFE 50, VJS T16 s6, scorer ViT-L (논문 ViT-g). batch 만 A6000 48 GB 용 (생성 1, VJS 2, VideoPhy 4).
# 판정 기준 (미리 정함): 구축 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음 (online 몸통). 비교 = vjs arm PC − wmreward arm PC (같은 slot 짝) 평균 > 0 (표를 보고 보고).
# 선행: 없음
# Run:     GPU=3 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_fullcfg.sh   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/{_data/physical_aware/bon_cands/<vp10 setting>_ncand4_stride1000/, bon_base, bon_wmreward, bon_vjs}/ncand=4/…,
#          표 …/_tables/physical_aware/videophy/<vp10 setting>/vjs_bon_matches_wmreward_bon_fullcfg/ncand4_stride1000/b24_table.{csv,json}
# Env:     A6000, conda env vd, GPU_LOCK flock, nice 10. 추정 (실측 아님): 생성 160 × 2–4 분 ≈ 5–11 h, VJS 160 × 1–3 분 ≈ 3–8 h, WMReward·VideoPhy ≈ 1 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-WMReward 재현·VJS reward 교체 (본 config)}"; TODO_TITLE="같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC"
TODO_CRITERION="구축 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호> 필수. GPU_LOCK 은 GPU 마다 따로, gpu_guard 는 서버 전체 GPU 를 보므로
#   (다른 연구자의 다른 GPU process·우리 다른 GPU 작업에도 멈춤) 기본 GPU_WAIT=0 YIELD_GPU=0 (env 로 다시 켤 수 있음).
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+$ ]] || { echo "[fullcfg] GPU=<번호 하나> 를 주세요 (예 GPU=2)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock}"   # Codex r1: lock 은 workdir 안
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2   # flock 전에 부모 폴더
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"
export B24_PROMPT_SRC="${B24_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B24_BUNDLE="${B24_BUNDLE:-vp10}" B24_N_PROMPTS="${B24_N_PROMPTS:-10}"
export B24_N_SLOTS="${B24_N_SLOTS:-4}" B24_SEED0="${B24_SEED0:-0}" B24_N_CAND="${B24_N_CAND:-4}" B24_SEED_STRIDE="${B24_SEED_STRIDE:-1000}"
export B24_GEN_H="${B24_GEN_H:-480}" B24_GEN_W="${B24_GEN_W:-832}" B24_GEN_T="${B24_GEN_T:-97}" B24_NFE="${B24_NFE:-50}" B24_GEN_BATCH="${B24_GEN_BATCH:-1}"
export B24_JT="${B24_JT:-16}" B24_JSTRIDE="${B24_JSTRIDE:-6}" B24_JBATCH="${B24_JBATCH:-2}" B24_VJS_SIGN="${B24_VJS_SIGN:-1}"
export B24_WM_BATCH="${B24_WM_BATCH:-8}" B24_VP_BATCH="${B24_VP_BATCH:-4}"
source "$(wd_shell common/physical_aware/vjs_bon_body.sh)" || exit 2
