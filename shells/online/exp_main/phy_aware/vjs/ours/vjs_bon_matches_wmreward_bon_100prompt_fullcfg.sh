#!/bin/bash
# WMReward 재현·VJS reward 교체 main table, prompt 100 × seed 1 (arm 마다 영상 100 개) — online A6000, offline 본 config (2026-11-24 사용자: "prompt 100 x seed 1로 가자")
# =====================================================================================================
# Exp: B24 (online A6000, 본 config) WMReward (arXiv 2601.10553) Best-of-N 을 Wan2.2-TI2V-5B 에서 재현 + 같은 후보 묶음에서 reward 만 정확 VJS 로 바꾼 arm
#      (arm: base = 후보 0 · wmreward = argmin surprise · vjs = argmax VJS). vjs_bon_matches_wmreward_bon.sh 와 같은 몸통, 값만 offline 본 config.
# 설정: VideoPhy 344 의 앞 100 prompt (vpfirst100; solid_solid 45 · solid_fluid 41 · fluid_fluid 14) × slot 1 × 후보 4 = 400 후보, + VideoPhy-2 (B24_VP2=1), 480×832×97, NFE 50, VJS T16 s6, scorer ViT-L (논문 ViT-g). batch 만 A6000 48 GB 용 (생성 1, VJS 2, VideoPhy 4).
# 근사 arm (2026-11-25 261201 TODO; 2026-11-26 사용자 "top-1에 대해서만" → aprx_top1 만): aprx_top1 = 같은 후보에서 S_1 = log max(σ_1, 1e-6) 최대 (sv_trunc.truncated_vjs) (VJS 측정의 sv 로 CPU 선택, 새 GPU 측정 없음), arm 마다 VideoPhy·VideoPhy-2.
# 판정 기준 (미리 정함): 구축 = base·wmreward·vjs 와 B24_ARMS (또는 B24_APRX_KS) 로 고른 arm 모두의 선택·VideoPhy·표가 모든 slot 에 있음 (online 몸통). 비교 = vjs arm PC − wmreward arm PC (같은 slot 짝) 평균 > 0 (표를 보고 보고).
# 선행: 없음
# 4-slot vp10 run 의 arm 폴더는 workdir/online/_bon_vp10x4_fullcfg_261124/ 로 옮김 (같은 results/videophy 에 다른 생성 조건을 섞지 않음).
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh --gpus 3   (H100 × 4: --hw h100 --num_gpus 4)   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 결과:    workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/{_data/physical_aware/bon_cands/vpfirst100_seed0_480x832x97_ncand4_stride1000/, bon_base, bon_wmreward, bon_vjs}/ncand=4/…,
#          표 …/_tables/physical_aware/videophy/vpfirst100_seed0_480x832x97/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/ncand4_stride1000/b24_table.{csv,json}
# Env:     A6000, conda env vd, GPU_LOCK flock, nice 10. 실측 (4-slot run): 생성 178 s·VJS 236 s /후보 → 400 후보 ≈ 46 GPU-h, WMReward·VideoPhy·VideoPhy-2 ≈ 2 h.
# =====================================================================================================
# 1. [Parser] (2026-11-27 사용자: GPU 수·batch 를 인자로): 인자는 env 로 바꿔 export (DETACH 로 다시 띄워도 유지). 같은 env 를 직접 줘도 됨.
#   --num_gpus N   GPU 를 쓰는 단계마다 python 에 --num_gpus N (data-parallel: GPU 마다 model·batch 하나, 결과는 N=1 과 같은 파일)   [B24_NUM_GPUS, 기본 1]
#   --gpus LIST    쓸 GPU 번호 (예 2 또는 0,1,2,3; 기본 GPU env, 없고 N>1 이면 0..N-1)                                     [GPU]
#   --hw a6000|h100  batch 기본값 묶음 [B24_HW]   --gen_batch·--vjs_batch·--wm_batch·--vp_batch N  단계별 batch (GPU 하나당) [B24_GEN_BATCH·B24_JBATCH·B24_WM_BATCH·B24_VP_BATCH]
while (( $# )); do
  case "$1" in --num_gpus|--gpus|--hw|--gen_batch|--vjs_batch|--wm_batch|--vp_batch) (( $# >= 2 )) || { echo "[fullcfg] $1 에 값이 없음" >&2; exit 2; };; esac
  case "$1" in
    --num_gpus) export B24_NUM_GPUS="$2"; shift 2;;
    --gpus) export GPU="$2"; shift 2;;
    --hw) export B24_HW="$2"; shift 2;;
    --gen_batch) export B24_GEN_BATCH="$2"; shift 2;;
    --vjs_batch) export B24_JBATCH="$2"; shift 2;;
    --wm_batch) export B24_WM_BATCH="$2"; shift 2;;
    --vp_batch) export B24_VP_BATCH="$2"; shift 2;;
    -h|--help) sed -n '2,/^# =====/p' "$0"; grep -E '^#   --' "$0"; exit 0;;
    *) echo "[fullcfg] 모르는 인자: $1 (--help)" >&2; exit 2;;
  esac
done
for _v in B24_NUM_GPUS B24_GEN_BATCH B24_JBATCH B24_WM_BATCH B24_VP_BATCH; do
  [[ -z "${!_v:-}" || "${!_v}" =~ ^[1-9][0-9]*$ ]] || { echo "[fullcfg] ${_v} 는 양의 정수: ${!_v}" >&2; exit 2; }
done
export B24_NUM_GPUS="${B24_NUM_GPUS:-1}"
# 이 shell 을 source 하는 진입 shell (예 …_official_cfg.sh) 은 자기 이름으로 _exp.sh 를 먼저 부르고 B24_EXP_READY=$$ 를 둠 (결과 key 가 진입 shell 것이 되게)
[[ "${B24_EXP_READY:-}" == "$$" ]] || source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-WMReward 재현·VJS reward 교체 main table prompt 100 (본 config)}"; TODO_TITLE="${TODO_TITLE:-같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC}"
TODO_CRITERION="${TODO_CRITERION:-구축 예 = base·wmreward·vjs 와 B24_ARMS (또는 B24_APRX_KS) 로 고른 arm 모두의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차}"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호> 필수. GPU_LOCK 은 GPU 마다 따로, gpu_guard 는 서버 전체 GPU 를 보므로
#   (다른 연구자의 다른 GPU process·우리 다른 GPU 작업에도 멈춤) 기본 GPU_WAIT=0 YIELD_GPU=0 (env 로 다시 켤 수 있음).
# GPU 고르기: --gpus (또는 GPU env, 없으면 CUDA_VISIBLE_DEVICES) 의 앞 N 개 (N = --num_gpus). N=1 은 GPU 번호를 꼭 줘야 함 (공용 서버),
#   N>1 이고 목록이 없으면 0..N-1. 겹친 번호는 거부. lock: N=1 은 단계마다 그 GPU 의 GPU_LOCK, N>1 은 쓰는 GPU 마다의 같은 lock 파일을
#   몸통이 run 내내 번호 순으로 잡음 (B24_GPU_LOCKS; Codex num_gpus r1).
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"
if [[ -z "${GPU}" ]]; then
  (( B24_NUM_GPUS > 1 )) || { echo "[fullcfg] GPU=<번호> 또는 --gpus <번호> 를 주세요 (예 --gpus 2)" >&2; exit 2; }
  GPU="$(seq -s, 0 $(( B24_NUM_GPUS - 1 )))"
fi
[[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[fullcfg] --gpus 는 GPU 번호를 쉼표로: ${GPU}" >&2; exit 2; }
IFS=, read -ra _GL <<< "${GPU}"
(( $(printf '%s\n' "${_GL[@]}" | sort -u | wc -l) == ${#_GL[@]} )) || { echo "[fullcfg] --gpus 에 같은 번호가 두 번: ${GPU}" >&2; exit 2; }
(( ${#_GL[@]} >= B24_NUM_GPUS )) || { echo "[fullcfg] --num_gpus ${B24_NUM_GPUS} > GPU 목록 ${GPU} 의 수" >&2; exit 2; }
GPU="$(IFS=,; echo "${_GL[*]:0:${B24_NUM_GPUS}}")"; export CUDA_VISIBLE_DEVICES="${GPU}"
export GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
if (( B24_NUM_GPUS == 1 )); then
  export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock}"   # Codex r1: lock 은 workdir 안
else
  export GPU_LOCK="" B24_GPU_LOCK_DIR="${B24_GPU_LOCK_DIR-${ROOT}/workdir/online/_locks}"   # 몸통이 a6000_gpu<g>.lock 을 GPU 마다
fi
echo "[fullcfg] GPU ${GPU} lock ${GPU_LOCK:-${B24_GPU_LOCK_DIR:-none}}" >&2
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2   # flock 전에 부모 폴더
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"
# batch 기본값 (env 로 덮어씀): B24_HW=a6000 (48 GB 실측: 생성 1 = 32 GB, VJS 2 = 30 GB) | h100 (80 GB 추정, 실측 아님: 생성 2, VJS 4, WMReward decode 16, VideoPhy 8)
case "${B24_HW:=a6000}" in a6000) _B=(1 2 8 4);; h100) _B=(2 4 16 8);; *) echo "[fullcfg] B24_HW 는 a6000|h100: ${B24_HW}" >&2; exit 2;; esac
export B24_PROMPT_SRC="${B24_PROMPT_SRC:-$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt}" B24_BUNDLE="${B24_BUNDLE:-vpfirst100}" B24_N_PROMPTS="${B24_N_PROMPTS:-100}"
export B24_N_SLOTS="${B24_N_SLOTS:-1}" B24_VP2="${B24_VP2:-1}" B24_APRX_KS="${B24_APRX_KS-1}" B24_SEED0="${B24_SEED0:-0}" B24_N_CAND="${B24_N_CAND:-4}" B24_SEED_STRIDE="${B24_SEED_STRIDE:-1000}"
export B24_GEN_H="${B24_GEN_H:-480}" B24_GEN_W="${B24_GEN_W:-832}" B24_GEN_T="${B24_GEN_T:-97}" B24_NFE="${B24_NFE:-50}" B24_GEN_BATCH="${B24_GEN_BATCH:-${_B[0]}}"
export B24_JT="${B24_JT:-16}" B24_JSTRIDE="${B24_JSTRIDE:-6}" B24_JBATCH="${B24_JBATCH:-${_B[1]}}" B24_VJS_SIGN="${B24_VJS_SIGN:-1}"
export B24_WM_BATCH="${B24_WM_BATCH:-${_B[2]}}" B24_VP_BATCH="${B24_VP_BATCH:-${_B[3]}}"
source "$(wd_shell common/physical_aware/vjs_bon_body.sh)" || exit 2
