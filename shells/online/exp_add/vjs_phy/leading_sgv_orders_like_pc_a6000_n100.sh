#!/bin/bash
# VJS 의 leading singular value 몇 개까지 물리 정보가 많은가 — scale up (영상 10 → 100), A6000 T16 (GT [보조 실험], 2026-11-24; scale up 실험의 일환)
# =====================================================================================================
# 실험 목표: VJS 에서 leading singular value 어디까지 physical information 이 많은지 안다 (leading_sgv_orders_like_pc_fullcfg.sh 와 같은 실험, 영상 10 → 100 개).
# Datasets:  OpenVid (jepa_sample 1000 개 중 길이 ≥ T/fps 초에서 seed 0 무작위; pilot_clips 는 20 개뿐), IntPhys 2 (Main; 장면 253 개 중 100 개, 장면마다 변형 하나 — Possible·Impossible 반씩, label 기록), 각 100 개 (LS_N_OPENVID · LS_N_INTPHYS2)
# 방법:      영상마다 full VJS (T16) · VideoPhy PC · singular value 전부 —> 근사 top-k VJS —> PC 순서 대 full·근사 순서: Kendall τ_b · Spearman ρ · NDCG@k
# 결과:      workdir/_analysis/physical_aware/leading_sgv_orders_like_pc_a6000_n100/{eval/<dataset>/sgv_order.{csv,json}, record/} (10 개 실험과 다른 폴더)
# Run:       GPU=2 bash shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh   T8 (4090 config): LS_T=8 …    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령)
# Env:       A6000 48 GB, conda env vd. VJS T=16 batch 2: 실측 236 s/영상·최대 29.6 GB (fullcfg 10 개) → 200 영상 ≈ 13 h + VideoPhy ≈ 1 h; dataset 마다 시간 상한 8 h (넘으면 같은 명령으로 이어서).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-VJS leading singular value 분석 (A6000, 100 개)}"; TODO_TITLE="PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2)"
TODO_CRITERION="구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호> 필수. GPU_LOCK 은 GPU 마다 따로, gpu_guard 는 서버 전체 GPU 를 보므로
#   (다른 연구자의 다른 GPU process·우리 다른 GPU 작업에도 멈춤) 기본 GPU_WAIT=0 YIELD_GPU=0 (env 로 다시 켤 수 있음).
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[fullcfg] GPU=<번호> 또는 목록 (예 GPU=2 · GPU=2,3) 을 주세요" >&2; exit 2; }
# multi-GPU (2026-11-27): GPU=2,3 이면 LS_NUM_GPUS 기본 = 장 수, GPU 마다 lock (LS_GPU_LOCK_TEMPLATE) 을 몸통이 모두 잡음. 몸통이 multi-GPU 판이어야 함.
IFS=, read -r -a _gl <<< "${GPU}"; export LS_NUM_GPUS="${LS_NUM_GPUS:-${#_gl[@]}}"
[[ "$(printf '%s\n' "${_gl[@]}" | sort | uniq -d)" == "" ]] || { echo "[fullcfg] GPU 목록에 같은 번호가 두 번: ${GPU}" >&2; exit 2; }
[[ "${LS_NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] && (( LS_NUM_GPUS <= ${#_gl[@]} )) || { echo "[fullcfg] LS_NUM_GPUS=${LS_NUM_GPUS} 는 1..GPU 목록 장 수 (${#_gl[@]})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${LS_NUM_GPUS}}")"; IFS=, read -r -a _gl <<< "${GPU}"   # 실제로 쓸 앞 N 장만 (Codex batch r16)
export NUM_GPUS="${LS_NUM_GPUS}"   # 공용 measure·videophy_eval 의 기본 (env NUM_GPUS) 도 같은 수로 (옛 몸통이 --num_gpus 를 안 넘겨도 맞게; Codex batch r19)
if (( ${#_gl[@]} > 1 )); then
  grep -q "LS_GPU_LOCK_TEMPLATE" "$(dirname "${BASH_SOURCE[0]}")/../../../others/physical_aware/leading_sgv_body.sh" \
    || { echo "[fullcfg] GPU 목록은 multi-GPU 몸통 (staging apply 뒤) 에서만" >&2; exit 2; }
fi
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
export LS_GPU_LOCK_TEMPLATE="${ROOT}/workdir/online/_locks/a6000_gpu{}.lock"
if (( ${#_gl[@]} > 1 )); then export GPU_LOCK=""   # GPU 마다 lock 은 몸통이 잡음
else export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock}"; fi   # Codex r1: lock 은 workdir 안
[[ -z "${GPU_LOCK}" || "$(realpath -m "${GPU_LOCK}")" == "${ROOT}/workdir/"* ]] || { echo "[fullcfg] GPU_LOCK 은 workdir 안: ${GPU_LOCK}" >&2; exit 2; }   # 만들기 전에 (Codex batch r17)
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2   # flock 전에 부모 폴더
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export LS_DATASETS="${LS_DATASETS:-openvid intphys2}" LS_N="${LS_N:-100}" LS_OV_POOL="${LS_OV_POOL:-jepa_sample}" LS_IP_ONE_PER_SCENE="${LS_IP_ONE_PER_SCENE:-1}" LS_SEED="${LS_SEED:-0}" LS_T="${LS_T:-16}" LS_FPS="${LS_FPS:-4}" LS_BATCH="${LS_BATCH:-2}"
export LS_VP_BATCH="${LS_VP_BATCH:-4}" LS_KS="${LS_KS:-1,2,4,8,16,32,64,128,256,512}" LS_NDCG_K="${LS_NDCG_K:-3}" LS_MAX_HOURS="${LS_MAX_HOURS:-8}"
source "$(wd_shell common/physical_aware/leading_sgv_body.sh)" || exit 2
