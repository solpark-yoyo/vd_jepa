#!/bin/bash
# VJS reward Flow-GRPO (준비만, online)
# =====================================================================================================
# Exp: `메인 실험` VJS triplet 선호 학습의 online RL 판 (2026-11-24): Flow-GRPO (group TP_G, reward = 정확 VJS, ref = LoRA off) LoRA.
# 목적: Flow-DPO (vjs_triplet_dpo) 다음 단계 후보. 사용자 결정 전에는 code·비용 추정만 (TP_GRPO_RUN=1 이 아니면 비용만 적고 exit 4).
# 판정 기준 (미리 정함): 학습 뒤 평가는 vjs_triplet_dpo 와 같은 VideoPhy 앞 100 (TP_EVAL_SET) seed 42 (SA·PC·VP2·u_mag; 이 shell 밖, 결정 뒤 붙임).
# 선행: triplet DB 의 prompts.csv (vjs_triplet_db_agrees_pc.sh) — 같은 100 prompt 로 rollout
# Run:     GPU=3 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_grpo.sh   (multi-GPU: GPU=0,1,2,3 bash shells/online/exp_main/phy_aware/vjs/ours/vjs_triplet_grpo.sh --num_gpus 4)  (비용만)   실행: TP_GRPO_RUN=1 GPU=3 bash …   Dry-run: DRY_RUN=1 …
# 값:      shells/online/physical_aware/_cfg.sh 의 TP_G* (group·NFE·KL·clip·lr·epoch·noise)   code: utils_local/physical_aware/vjs_grpo.py
# 결과:    비용 workdir/<mode>/exp_main/<ckpt>/_runs/physical_aware/vjs_triplet_grpo/eval/grpo_cost.json,
#          LoRA ckpt/lora_ckpt/ours/<ckpt>/vjs_triplet_grpo/vjs_triplet_pref/<hp>/seed=S, rollout record = method 폴더 record/train/rollouts/
# Env:     A6000 48 GB 한 장 (GPU=<n>), GPU 마다 lock
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS reward Flow-GRPO (준비만)}"
TODO_TITLE="Flow-GRPO (group TP_G, reward = 정확 VJS) LoRA: 비용 추정 / (TP_GRPO_RUN=1) 학습"; TODO_CRITERION="준비만: 비용 추정 파일 (학습은 사용자 결정 뒤)"
# --num_gpus N (또는 env NUM_GPUS; 2026-11-27 모든 실험 공통): GPU=<번호[,번호…]> 의 앞 N 장. N > 그 수 → exit 2
for ((_i = 1; _i <= $#; _i++)); do _a="${!_i}"; if [[ "${_a}" == --num_gpus ]]; then _j=$((_i + 1)); (( _j <= $# )) || { echo "--num_gpus 뒤에 값이 없음" >&2; exit 2; }; NUM_GPUS="${!_j}"; elif [[ "${_a}" == --num_gpus=* ]]; then NUM_GPUS="${_a#--num_gpus=}"; [[ -n "${NUM_GPUS}" ]] || { echo "--num_gpus= 값이 비었음" >&2; exit 2; }; fi; done
export NUM_GPUS="${NUM_GPUS:-1}"; [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "[vjs_triplet_grpo] --num_gpus 는 1 이상 정수: ${NUM_GPUS}" >&2; exit 2; }
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[vjs_triplet_grpo] GPU=<번호[,번호…]> 를 주세요 (예 GPU=3, GPU=0,1,2,3)" >&2; exit 2; }
IFS=, read -r -a _gl <<< "${GPU}"; (( NUM_GPUS <= ${#_gl[@]} )) || { echo "[vjs_triplet_grpo] --num_gpus ${NUM_GPUS} > 보이는 GPU ${#_gl[@]} 장 (GPU=${GPU})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${NUM_GPUS}}")"; unset _i _j _a _gl   # 앞 N 장만
[[ "$(tr , '\n' <<< "${GPU}" | sort -u | wc -l)" == "${NUM_GPUS}" ]] || { echo "GPU=${GPU}: 같은 GPU 번호가 두 번 (lock 이 걸림)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" TP_GPU="${GPU}" GPU_WAIT=0 YIELD_GPU=0
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh" || exit 2
if [[ "${GPU}" == *,* ]]; then   # GPU 여러 장: GPU 마다 lock (단일 GPU 작업과 같은 파일) 을 번호 순으로 모두 잡음 (몸통 gstage), 묶음 lock 은 없음
  export GPU_LOCK="" TP_GPU_LOCKS="$(for _g in $(tr , '\n' <<< "${GPU}" | sort -n); do printf '%s ' "${ROOT}/workdir/online/_locks/a6000_gpu${_g}.lock"; done)"
else export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock}"; fi
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"
WAN="${WAN_CKPT:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"; CKPT="$(basename "${WAN}")"
TODO_RUN_DIR="$(wd_run "${CKPT}" "${TODO_ID}")" || exit 2; TODO_LAYOUT=erc
source "${ROOT}/shells/others/physical_aware/_todo.sh"; need_ori; source "${ROOT}/shells/others/physical_aware/_stage.sh"
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
# 학습 prompt = 실영상 (SSv2) DB 의 caption 100 (2026-11-25 사용자: 실영상 DPO 와 같은 prompt 집합), rollout 크기 = 평가와 같은 TP_GEN_* (480×832×97)
DBNAME="ssv2${TR_N}x${TR_K}_jT${TR_JT}fps${TR_FPS}"
DB="$(wd_data "${CKPT}" vjs_triplets "${DBNAME}")" || exit 2; PROMPTS="${DB}/record/enc_${TR_H}x${TR_W}x${TR_T}/prompts.csv"
MD="$(wd_method_dir "${CKPT}" vjs_triplet_grpo res="${TP_GEN_H}x${TP_GEN_W}x${TP_GEN_T}" lr="${TP_G_LR}" rank="${TP_RANK}" G="${TP_G}" kl="${TP_G_KL}" clip="${TP_G_CLIP}" \
  nfe="${TP_G_NFE}" db="${DBNAME}" seed="${TP_SEED}")" || exit 2
LD="${ORI_DIR}/ckpt/lora_ckpt/ours/${CKPT}/vjs_triplet_grpo/vjs_triplet_pref/r${TP_RANK}_lr${TP_G_LR}_G${TP_G}_nfe${TP_G_NFE}_kl${TP_G_KL}_clip${TP_G_CLIP}_ep${TP_G_EPOCHS}_${DBNAME}/seed=${TP_SEED}"
ST="${TODO_RUN_DIR}/record/stage_times.csv"
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 비용 추정 입력 (A6000 실측 기본, 480×832×97: NFE 50 생성 ≈ 165 s/영상, 정확 VJS T16 s6 ≈ 235 s/영상, rollout·단계 학습 ≈ 14 s (DPO 27 s/step 에서 추정); TP_GRPO_RUN=1 TP_G_ITERS=1 로 실측)
COST=("${PYC[@]}" -m utils_local.physical_aware.vjs_grpo cost --n_prompts "${TP_N_PROMPTS}" --group "${TP_G}" --epochs "${TP_G_EPOCHS}" --gen_s "${TP_G_GEN_S:-165}" \
  --vjs_s "${TP_G_VJS_S:-235}" --nfe "${TP_G_NFE}" --nfe_ref "${TP_NFE}" --train_s "${TP_G_TRAIN_S:-14}")
# 2. [Run]
run mkdir -p "${TODO_RUN_DIR}/eval"
if [[ "${DRY_RUN}" == 1 ]]; then run "${COST[@]}"; else "${COST[@]}" | tee "${TODO_RUN_DIR}/eval/grpo_cost.json" | tee -a "${LOG}"; fi
if [[ "${TP_GRPO_RUN:-0}" != 1 ]]; then
  [[ "${DRY_RUN}" == 1 ]] || finish "준비" "$(cat "${TODO_RUN_DIR}/eval/grpo_cost.json")" "GRPO 는 준비만 (비용 추정; 실행은 TP_GRPO_RUN=1)" "${TODO_RUN_DIR}/eval/grpo_cost.json"
  [[ "${DRY_RUN}" == 1 ]] || exit 4
fi
[[ -f "${PROMPTS}" || "${DRY_RUN}" == 1 ]] || die "triplet DB prompts 없음: ${PROMPTS} (먼저 vjs_triplet_db_agrees_pc.sh)" 3
stage grpo_train 1 /usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    "${PY}" -m utils_local.physical_aware.vjs_grpo train --ckpt "${WAN}" --vjepa "${JM}" --prompts "${PROMPTS}" --out "${LD}" \
    --record_dir "$(wd_train_record "${MD}")/rollouts" --group "${TP_G}" --nfe "${TP_G_NFE}" --epochs "${TP_G_EPOCHS}" --iters "${TP_G_ITERS}" --lr "${TP_G_LR}" \
    --rank "${TP_RANK}" --kl "${TP_G_KL}" --clip "${TP_G_CLIP}" --noise "${TP_G_NOISE}" --H "${TP_GEN_H}" --W "${TP_GEN_W}" --T "${TP_GEN_T}" --vjs_T "${TP_JT}" \
    --vjs_stride "${TP_JS}" --vjs_batch "${TP_JBATCH}" --vjs_sign "${TP_VJS_SIGN}" --seed "${TP_SEED}" --stop_after "${TP_STOP_AFTER:-0}" --num_gpus "${NUM_GPUS:-1}" || die "GRPO 학습 실패 (같은 명령으로 이어서)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
[[ -f "${LD}/lora.safetensors" ]] || { finish "중단" null "GRPO 학습이 끝나지 않음 (TP_STOP_AFTER 등; 같은 명령으로 이어서)" "${LD}"; exit 130; }
finish "완료" null "GRPO LoRA 학습 끝 (평가는 vjs_triplet_dpo 와 같은 틀로 따로)" "${LD}" "${ST}"
