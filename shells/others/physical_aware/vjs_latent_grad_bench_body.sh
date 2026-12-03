#!/bin/bash
# x_t 까지 흘린 VJS loss gradient 비교 몸통 (online·offline 공통). aprx_vjs_latent_grad_matches_exact.sh 가 TODO_*·LG_* 를 정하고 source.
#   ① vjs_latent_grad_bench run (GPU): prompt 마다 Wan 생성 latent → σ 마다 x_t → 방법마다 ∂loss/∂x_t (정확값 record/ref/) → record/rows.jsonl
#   ② vjs_latent_grad_bench table (CPU): eval/latent_grad_bench.{csv,json}
#   폴더 (분석 실험, wd_analysis): workdir/_analysis/physical_aware/<결과 key>/{eval/, record/{rows.jsonl, ref/, keys.json, condition.json, stage_times.csv, log/}}
TODO_LAYOUT=erc
LG_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${LG_SH_DIR}/_todo.sh" || exit 1
source "${LG_SH_DIR}/_stage.sh"
need_ori
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"; WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
for f in "${JM}/model.safetensors" "${WAN}/model_index.json" "${LG_PROMPTS}"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "없음: ${f}" 3; done
EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"; ST="${RECORD_DIR}/stage_times.csv"
echo "[${TODO_ID}] (${MODE}) prompt ${LG_PROMPT_IDS} seed ${LG_SEED} | ${LG_H}×${LG_W}×${LG_T} nfe ${LG_NFE} | σ ${LG_SIGMAS} | VJS T=${LG_JT} stride ${LG_JSTRIDE} | 방법 ${LG_METHODS} | exact offload ${LG_EXACT_OFFLOAD}" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${EVAL_DIR}" "${RECORD_DIR}"
[[ "${DRY_RUN}" == 1 || -z "${GPU_LOCK:-}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 2. [Run]
stage bench 1 "${PYE[@]}" -m utils_local.physical_aware.vjs_latent_grad_bench run --ckpt "${WAN}" --vjepa "${JM}" --prompts "${LG_PROMPTS}" \
    --prompt_ids "${LG_PROMPT_IDS}" --seed "${LG_SEED}" --H "${LG_H}" --W "${LG_W}" --T "${LG_T}" --nfe "${LG_NFE}" --guidance "${LG_GUIDANCE}" \
    --sigmas "${LG_SIGMAS}" --methods "${LG_METHODS}" --jepa_T "${LG_JT}" --jepa_stride "${LG_JSTRIDE}" --jac_chunk "${LG_JAC_CHUNK}" \
    --ref_chunk "${LG_REF_CHUNK}" --p "${LG_P}" --q "${LG_Q}" --exact_offload "${LG_EXACT_OFFLOAD}" --vae_vjp "${LG_VAE_VJP}" --record_dir "${RECORD_DIR}" --gpu_lock_dir "${GB_GPU_LOCK_DIR}"
rc=$?
[[ ${rc} == 130 || ${rc} == 143 ]] && { finish "중단" null "신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 130; }
[[ ${rc} == 0 || ${rc} == 3 ]] || die "latent gradient 비교 실패 rc=${rc} (같은 명령으로 이어서)" "${rc}"
stage table 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_latent_grad_bench table --rows "${RECORD_DIR}/rows.jsonl" --out_dir "${EVAL_DIR}" \
    --keys "${RECORD_DIR}/keys.json" --methods "${LG_METHODS}"
trc=$?
[[ ${trc} == 0 || ${trc} == 4 ]] || die "표 실패 rc=${trc}"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$(awk -F, 'NR>1 && $2=="all"{printf "%s cos_xt %.3f peak %.0f MiB; ", $1, $4, $8}' "${EVAL_DIR}/latent_grad_bench.csv")"
if [[ ${rc} == 3 || ${trc} == 4 ]]; then finish "미완료" null "빠지거나 실패 (OOM 포함) 한 (영상σ, 방법) 있음 (eval json missing·oom) | ${msg}" "${EVAL_DIR}/latent_grad_bench.csv" "${ST}"; exit 3; fi
finish "완료" null "${msg:-표 없음}" "${EVAL_DIR}/latent_grad_bench.csv" "${ST}"
