#!/bin/bash
# VJS 와 PC·WMReward 상관 (B21) — online A6000, offline 본 config
# =====================================================================================================
# Exp: B21 (online A6000, 본 config) _gen_rank_stage_fullcfg 영상에서 정확 VJS·WMReward 순위 대 VideoPhy PC. _rank_corr_stage.sh 와 같은 몸통.
# 판정 기준 (미리 정함, offline 과 같음): 예 = PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05; 유효 prompt < 5 면 판단 불가.
#   online 몸통은 판정 파일을 쓰지 않음 (B21_JUDGE=0 강제) → 위 기준은 표 (b21_corr·proxy_pc) 를 보고 적용.
# 선행: _gen_rank_stage_fullcfg (같은 B20_* 값)
# Run:     GPU=2 bash shells/online/exp_add/vjs_phy/_rank_corr_stage_fullcfg.sh   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 값:      B20_* 는 _gen_rank_stage_fullcfg.sh 와 같게, B21_* 는 offline 값 (VideoPhy batch 만 4)
# 결과:    vjs_rank/{eval/physical_aware/{videophy,videophy2,vjs_corr,proxy_pc}/10/, record/videophy/10/{videophy,wmreward}}
# Env:     A6000, conda env vd, GPU_LOCK flock, nice 10
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS 와 PC·WMReward 상관 (본 config)}"; TODO_TITLE="B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차)"
TODO_CRITERION="표로 판단 (online 몸통은 판정 안 함): PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호> 필수. GPU_LOCK 은 GPU 마다 따로, gpu_guard 는 서버 전체 GPU 를 보므로
#   (다른 연구자의 다른 GPU process·우리 다른 GPU 작업에도 멈춤) 기본 GPU_WAIT=0 YIELD_GPU=0 (env 로 다시 켤 수 있음).
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+$ ]] || { echo "[fullcfg] GPU=<번호 하나> 를 주세요 (예 GPU=2)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock}"   # Codex r1: lock 은 workdir 안
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2   # flock 전에 부모 폴더
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export B20_PROMPT_SRC="${B20_PROMPT_SRC:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" B20_BUNDLE="${B20_BUNDLE:-vp10}" B20_N_PROMPTS="${B20_N_PROMPTS:-10}"
export B20_N_SEEDS="${B20_N_SEEDS:-100}" B20_SEED0="${B20_SEED0:-0}" B20_GEN_H="${B20_GEN_H:-480}" B20_GEN_W="${B20_GEN_W:-832}" B20_GEN_T="${B20_GEN_T:-97}" B20_NFE="${B20_NFE:-50}"
export B20_JT="${B20_JT:-16}" B20_JSTRIDE="${B20_JSTRIDE:-6}"
export B21_VP_CHUNK="${B21_VP_CHUNK:-32}" B21_VP2="${B21_VP2:-1}" B21_VP_BATCH="${B21_VP_BATCH:-4}" B21_WM_BATCH="${B21_WM_BATCH:-8}" B21_N_PERM="${B21_N_PERM:-10000}"
export B21_JUDGE=0 B21_MIN_PROMPTS="${B21_MIN_PROMPTS:-5}"
source "$(wd_shell common/physical_aware/gen_rank_corr_body.sh)" || exit 2
