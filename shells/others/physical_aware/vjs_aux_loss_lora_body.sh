#!/bin/bash
# B3c: VJS 보조 loss LoRA (base + λ·VJS) — 몸통 (online·offline 공통). vjs_aux_loss_lora_improves_phys.sh 가 source.
#   L = L_base (실제 OpenVid clip latent 의 flow matching) + λ·L_vjs (같은 forward 의 x̂0 → VAE decode → V-JEPA 2 → −근사 VJS S_k)
#   = 주제 A 의 PGML·LPMC (base + λ·motion loss) 와 같은 꼴. λ = λ0·‖∇L_base‖/‖∇L_vjs‖ (AUX_LAMBDA_MODE=fixed 면 λ0).
#   ① 학습 clip latent (utils_local/jepa_reward/aux_data.py → workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/… (wd_latent_dir;
#      옛 datasets/physical_aware/aux_latents/<이름>/manifest.json 이 있으면 그것); clip 목록
#      examples/assets/physical_aware/b3c_train_clips.csv = vd_pgml examples/assets/train_clips.csv 사본, 영상 datasets/openvid/pilot_clips/)
#   ② LoRA 학습 (aux.py → lora/) + loss 곡선 ③ gen after (B3 와 같은 prompt·seed) ④ 정확 VJS after ⑤ before/after 표 (before = B3/gen_before)
#   LORA_ALGO (기본 2) = aux.py --algo (2 = 2026-11-17 수정판: clamp 미분, 반복 frame 합, seed 고정, batch_of_v2, 지문; 1 = 옛 판 재현).
#     옛 판 lora/ 에 2 로 돌리면 aux.py 가 멈춤 (섞지 않음). 판정 방향 = AUX_SIGN, 점수 누락 → 판단 불가 (exit 6).
#   폴더: workdir/<MODE>/physical_aware/B3c/{lora/{train_log.csv,resume.pt,lora.safetensors,loss_curve.*}, gen_after/, before_after.*, loss_curve.*, B3c.json}
TODO_TITLE="VJS 를 보조 loss 로 한 LoRA (L_base + λ·VJS, x̂0 에 VJS)"
TODO_CRITERION="예 = LoRA 뒤 같은 prompt·seed video 의 정확 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)"
TODO_CRITERION+=" (판정식 report.verdict: sign·평균 delta > 0 · 개선 수 > 악화 수 · 양쪽 부호 p<0.05 · 점수 누락 없음; sign = AUX_SIGN=−1 이면 '오름' 대신 '내림')"
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
need_prev B2 must_yes                   # 조건부 (B3 와 같음). 시험은 FORCE=1
if [[ "${MODE}" == online ]]; then : "${AUX_CLIPS:=2}" "${AUX_STEPS:=2}" "${AUX_BATCH:=1}" "${AUX_K:=3}" "${AUX_OFFLOAD:=1}"
else : "${AUX_CLIPS:=0}" "${AUX_STEPS:=200}" "${AUX_BATCH:=1}" "${AUX_K:=8}" "${AUX_OFFLOAD:=0}"; fi
: "${AUX_T:=${GEN_T}}" "${AUX_H:=${GEN_H}}" "${AUX_W:=${GEN_W}}" "${AUX_LR:=${LR:-1e-4}}" "${AUX_LAMBDA_MODE:=gradnorm}" "${AUX_LAMBDA0:=0.1}"
: "${AUX_P:=2}" "${AUX_Q:=1}" "${AUX_SIGN:=1}" "${AUX_JT:=${JT}}" "${AUX_JSTRIDE:=${JSTRIDE}}" "${AUX_STOP_AFTER:=0}"
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -f "${WAN}/model_index.json" || "${DRY_RUN}" == 1 ]] || die "Wan2.2-TI2V-5B 없음: ${WAN} (WAN_CKPT=…)" 3
[[ -f "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음: ${JM}" 3
CLIPS="${AUX_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
# 학습 latent 캐시 = workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<이름> (wd_latent_dir; 옛 datasets/…/aux_latents/<이름>/manifest.json 이 있으면 그것)
DATA="$(wd_latent_dir "$(basename "${WAN}")" "wan22_${AUX_H}x${AUX_W}_T=${AUX_T}")" || die "학습 latent 폴더 조립 실패" 2
PROMPTS="${PROMPTS:-${ROOT}/examples/assets/physical_aware/b3_prompts.txt}"
BEFORE="${RES_ROOT}/B3/gen_before"; AFTER="${RES_DIR}/gen_after"; LORA_DIR="${RES_DIR}/lora"; JC="jepa_T=${JT}_stride=${JSTRIDE}"
echo "[B3c] (${MODE}) data ${AUX_CLIPS:-all} clip ${AUX_H}×${AUX_W}×${AUX_T} | LoRA steps=${AUX_STEPS} batch=${AUX_BATCH} rank=${RANK} lr=${AUX_LR} | λ ${AUX_LAMBDA_MODE} λ0=${AUX_LAMBDA0} | VJS k=${AUX_K} p=${AUX_P} q=${AUX_Q} sign=${AUX_SIGN} JEPA(학습) T=${AUX_JT} stride=${AUX_JSTRIDE} | 평가 JEPA T=${JT} stride=${JSTRIDE}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
gen()     { run gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS}" --limit_prompts "${LIMIT_PROMPTS:-0}" \
              --n_seeds "${N_SEEDS}" --seed0 "${SEED0:-0}" --H "${GEN_H}" --W "${GEN_W}" --T "${GEN_T}" --nfe "${NFE}" \
              --batch_size "${GEN_BATCH}" --rank "${RANK}" --cpu_offload "${CPU_OFFLOAD}" "$@"; }
measure() { run gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${JT}" --stride "${JSTRIDE}" --window center \
              --batch_size "${BATCH}" --yield_gpu "${YIELD_GPU:-0}" "$@"; }
plot_loss() {  # plot_loss <lora 폴더> [arm] (vjs_reward_lora_body.sh 와 같음)
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.plot_loss --log "$1" ${2:+--arm "$2"} --id "${TODO_ID}" \
      --name "${TODO_NAME}" --copy_to "${RES_DIR}" || echo "[${TODO_ID}] loss 곡선 건너뜀"
  [[ "${DRY_RUN}" == 1 ]] && return 0
  local d; d=$("${PY}" -c "import json,sys;v=json.load(open(sys.argv[1])).get('loss_decreased');print('null' if v is None else str(v).lower())" \
      "${RES_DIR}/loss_curve${2:+_$2}.json" 2>/dev/null || echo null)
  EXTRA_JSON="${EXTRA_JSON:+${EXTRA_JSON}, }\"loss_decreased${2:+_$2}\": ${d}"
}
# 2. [Run]
run gpu "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
    --limit "${AUX_CLIPS}" --H "${AUX_H}" --W "${AUX_W}" --T "${AUX_T}" || die "학습 clip latent 실패"
run gpu "${PYE[@]}" -m utils_local.jepa_reward.aux --ckpt "${WAN}" --vjepa "${JM}" --data "${DATA}" --out "${LORA_DIR}" \
    --steps "${AUX_STEPS}" --batch_size "${AUX_BATCH}" --lr "${AUX_LR}" --rank "${RANK}" --seed "${TRAIN_SEED:-0}" \
    --lambda_mode "${AUX_LAMBDA_MODE}" --lambda0 "${AUX_LAMBDA0}" --k "${AUX_K}" --p "${AUX_P}" --q "${AUX_Q}" --sign "${AUX_SIGN}" \
    --jepa_T "${AUX_JT}" --jepa_stride "${AUX_JSTRIDE}" --offload_transformer "${AUX_OFFLOAD}" --stop_after "${AUX_STOP_AFTER}" \
    --algo "${LORA_ALGO:-2}" \
    || die "B3c 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
if [[ "${DRY_RUN}" != 1 && ! -f "${LORA_DIR}/lora.safetensors" ]]; then
  finish "중단" null "B3c 학습이 step $(tail -1 "${LORA_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (AUX_STOP_AFTER; 같은 명령으로 이어서)" "${LORA_DIR}"
  exit 130
fi
plot_loss "${LORA_DIR}"
gen --out "${BEFORE}" || die "gen before 실패"                       # B3 가 이미 했으면 건너뜀
measure --data_root "${BEFORE}" --list "${BEFORE}/list.csv" --out "${BEFORE}/${JC}" || die "JEPA before 실패"
gen --out "${AFTER}" --lora "${LORA_DIR}/lora.safetensors" || die "gen after 실패"
measure --data_root "${AFTER}" --list "${AFTER}/list.csv" --out "${AFTER}/${JC}" || die "JEPA after 실패"
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.report --list "${BEFORE}/list.csv" --before "${BEFORE}/${JC}/scores.jsonl" \
    --after "${AFTER}/${JC}/scores.jsonl" --after_list "${AFTER}/list.csv" --out_dir "${RES_DIR}" || die "report 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${RES_DIR}/before_after.json"
out=$(env PYTHONPATH="${ROOT}" "${PY}" -c "from utils_local.jepa_reward.report import verdict_cli; verdict_cli()" "${J}" score "${AUX_SIGN}") \
  || die "판정 계산 실패 (${J})"
IFS=$'\t' read -r v msg <<< "${out}"
[[ -n "${v}" ]] || die "판정이 비어 있음 (${J})"
finish "${v}" "$(cat "${J}")" "${msg} (B2 판정이 '예' 가 아니면 FORCE 시험)" "${J}" "${RES_DIR}/before_after.csv" "${RES_DIR}/before_after.png" "${LORA_DIR}" "${RES_DIR}/loss_curve.png"
[[ "${v}" == "판단 불가" ]] && exit 6
exit 0
