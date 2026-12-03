#!/bin/bash
# 생성 영상 VJS 측정·상하위 선별 (B20) — online A6000, offline 본 config
# =====================================================================================================
# Exp: B20 (online A6000, 본 config) 같은 prompt × 여러 seed 생성 영상 (Wan2.2-TI2V-5B, LoRA 없음) 의 정확 VJS 순위·상위/하위 목록. _gen_rank_stage.sh 와 같은 몸통.
# 목적: full_vjs_and_wmreward_track_pc_fullcfg 의 1 단계. prompts_vp10.txt 10 × seed 100 (0–99) = 1,000 영상, 480×832×97, NFE 50, 정확 VJS T=16 stride 6, 상위·하위 10.
# 판정 기준 (미리 정함): 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 B20_TOPK 개 목록.
# 선행: 없음
# Run:     GPU=2 bash shells/online/exp_add/vjs_phy/_gen_rank_stage_fullcfg.sh   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 값:      아래 B20_* (_rank_corr_stage_fullcfg.sh 와 같아야 같은 폴더). batch 만 A6000 48 GB 용: 생성 1, VJS 2 (offline 은 2·4; T16 batch 4 ≈ 55–60 GB 추정)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/{results/videophy, eval/physical_aware/vjs/10, record/videophy/10}, 판정 …/_runs/physical_aware/B20_fullcfg/eval/
# Env:     A6000, conda env vd, GPU_LOCK flock·양보·nice 10 (online _cfg.sh)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-생성 영상 VJS 측정·상하위 선별 (본 config)}"; TODO_TITLE="같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록"
TODO_CRITERION="예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)"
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
export B20_GEN_BATCH="${B20_GEN_BATCH:-1}" B20_JBATCH="${B20_JBATCH:-2}" B20_TOPK="${B20_TOPK:-10}" B20_VJS_SIGN="${B20_VJS_SIGN:-1}"
source "$(wd_shell common/physical_aware/gen_rank_body.sh)" || exit 2
