#!/bin/bash
# B3·B4 몸통 (online·offline 공통): JEPA-SCORE reward 로 Wan2.2-TI2V-5B LoRA fine-tuning (reward-weighted flow matching).
#   vjs_reward_lora_improves_phys.sh (REWARD=score) / contrastive_vjs_beats_single_vjs.sh (REWARD=contrastive) 가 TODO_ID·TODO_TITLE·TODO_CRITERION·REWARD 를 정하고 source.
#   ① gen before (B3/gen_before; B4 도 이것을 씀) ② JEPA-SCORE before (+ B4: time-shuffle 판) ③ reward → weights.csv
#   ④ LoRA 학습 (lora/) ⑤ gen after (같은 prompt·seed + LoRA) ⑥ JEPA-SCORE after (+ shuffle) ⑦ before/after 표·그림
#   폴더: workdir/<MODE>/physical_aware/B3/{gen_before/{videos,latents,emb,list.csv,gen_log.csv,jepa_<cond>/}, weights.csv, lora/,
#         gen_after/{…, jepa_<cond>/}, before_after.{csv,json,png}, B3.json, log/}
#         B4: weights.csv, lora/, gen_after/, jepa_before_shuffle/, before_after.{csv,json,png}, before_after_reward.png, B4.json
#   이어 하기: 단계마다 python 이 끝난 단위 (video, step) 를 건너뜀 → 같은 명령을 다시 실행.
#   GPU 단계는 GPU_LOCK (파일) 이 있으면 flock 으로 잡고 돈다 (공용 4090 에서 다른 주제와 번갈아).
#   LORA_ALGO (기본 2) = train.py --algo: 2 = 2026-11-17 Codex r1 수정판, 1 = 옛 판 (끝난 LoRA 재현). 옛 판 LoRA 가 있는 lora/ 에
#     2 로 돌리면 train.py 가 "다른 설정" 으로 멈춤 (섞지 않음) → 옛 결과를 옮기거나 LORA_ALGO=1.
#   판정 (2026-11-17): 개선 방향 = SIGN (B2 reward_sign; −1 이면 원점수 내림), 점수 누락이 있으면 '판단 불가' (exit 6), report.verdict.
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
need_prev B2 must_yes                       # 조건부: B2 가 '예' (score 가 plausibility 와 대응) 일 때만. 시험은 FORCE=1
[[ "${REWARD}" == contrastive ]] && need_prev B3
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
[[ -f "${WAN}/model_index.json" || "${DRY_RUN}" == 1 ]] || die "Wan2.2-TI2V-5B 없음: ${WAN} (WAN_CKPT=…)" 3
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -f "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음: ${JM} (MODEL_KEY=…)" 3
PROMPTS="${PROMPTS:-${ROOT}/examples/assets/physical_aware/b3_prompts.txt}"
BEFORE="${RES_ROOT}/B3/gen_before"; AFTER="${RES_DIR}/gen_after"; LORA_DIR="${RES_DIR}/lora"
JC="jepa_T=${JT}_stride=${JSTRIDE}"
# B2 reward_sign: 파일이 없거나 읽지 못하면 멈춤 (DRY_RUN 은 1); 값이 0·없음 (B2 가 '예' 가 아님 = FORCE 시험) 이면 설계대로 +1
SIGN=$("${PY}" -c "import json,sys;r=json.load(open(sys.argv[1])).get('reward_sign',0);print(r if r else 1)" "${RES_ROOT}/B2/B2_detail.json" 2>/dev/null) \
  || { [[ "${DRY_RUN}" == 1 ]] && SIGN=1; } || die "B2 reward_sign 을 못 읽음: ${RES_ROOT}/B2/B2_detail.json" 3
TODO_CRITERION+=" (판정식 report.verdict: sign·평균 delta > 0 · 개선 수 > 악화 수 · 양쪽 부호 p<0.05 · 점수 누락 없음)"
[[ "${SIGN}" == -* ]] && TODO_CRITERION+=" (B2 reward_sign = ${SIGN}: '오름' 은 sign·delta 기준 = 원점수 내림)"
echo "[${TODO_ID}] (${MODE}) REWARD=${REWARD} prompts=${LIMIT_PROMPTS:-all}×${N_SEEDS} H=${GEN_H} W=${GEN_W} T=${GEN_T} nfe=${NFE} GEN_BATCH=${GEN_BATCH} | LoRA steps=${STEPS} batch=${TRAIN_BATCH} rank=${RANK} lr=${LR} | JEPA T=${JT} stride=${JSTRIDE} BATCH=${BATCH} | sign=${SIGN}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${NICE:+nice -n "${NICE}"} "${PY}")
gen()     { run gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS}" --limit_prompts "${LIMIT_PROMPTS:-0}" \
              --n_seeds "${N_SEEDS}" --seed0 "${SEED0:-0}" --H "${GEN_H}" --W "${GEN_W}" --T "${GEN_T}" --nfe "${NFE}" \
              --batch_size "${GEN_BATCH}" --rank "${RANK}" --cpu_offload "${CPU_OFFLOAD}" "$@"; }
measure() { run gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${JT}" --stride "${JSTRIDE}" --window center \
              --batch_size "${BATCH}" --yield_gpu "${YIELD_GPU:-0}" "$@"; }
# 2. [Run]
if [[ "${REWARD}" == score ]]; then
  gen --out "${BEFORE}" || die "gen before 실패"
  measure --data_root "${BEFORE}" --list "${BEFORE}/list.csv" --out "${BEFORE}/${JC}" || die "JEPA before 실패"
fi
SHUF=(); SHUF_A=()
if [[ "${REWARD}" == contrastive ]]; then
  measure --data_root "${BEFORE}" --list "${BEFORE}/list.csv" --out "${RES_DIR}/jepa_before_shuffle" --transform shuffle || die "JEPA before shuffle 실패"
  SHUF=(--scores_shuffle "${RES_DIR}/jepa_before_shuffle/scores.jsonl")
fi
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.reward --list "${BEFORE}/list.csv" --scores "${BEFORE}/${JC}/scores.jsonl" \
    "${SHUF[@]}" --mode "${REWARD}" --beta "${BETA}" --sign "${SIGN}" --out "${RES_DIR}/weights.csv" || die "reward 실패"
run gpu "${PYE[@]}" -m utils_local.jepa_reward.train --ckpt "${WAN}" --gen_dir "${BEFORE}" --weights "${RES_DIR}/weights.csv" --out "${LORA_DIR}" \
    --steps "${STEPS}" --batch_size "${TRAIN_BATCH}" --lr "${LR}" --rank "${RANK}" --seed "${TRAIN_SEED:-0}" --stop_after "${STOP_AFTER:-0}" \
    --algo "${LORA_ALGO:-2}" || die "LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
if [[ "${DRY_RUN}" != 1 && ! -f "${LORA_DIR}/lora.safetensors" ]]; then   # STOP_AFTER 로 멈춘 경우
  finish "중단" null "LoRA 학습이 step $(tail -1 "${LORA_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (STOP_AFTER; 같은 명령으로 이어서)" "${LORA_DIR}"
  exit 130
fi
# loss 곡선 (CPU): train_log 옆과 이 TODO 결과 폴더에 loss_curve{,_<arm>}.{png,json}; png 가 train_log 보다 새 것이면 건너뜀
plot_loss() {  # plot_loss <lora 폴더> [arm]
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.plot_loss --log "$1" ${2:+--arm "$2"} --id "${TODO_ID}" \
      --name "${TODO_NAME}" --copy_to "${RES_DIR}" || echo "[${TODO_ID}] loss 곡선 건너뜀"
  [[ "${DRY_RUN}" == 1 ]] && return 0
  local d; d=$("${PY}" -c "import json,sys;v=json.load(open(sys.argv[1])).get('loss_decreased');print('null' if v is None else str(v).lower())" \
      "${RES_DIR}/loss_curve${2:+_$2}.json" 2>/dev/null || echo null)
  EXTRA_JSON="${EXTRA_JSON:+${EXTRA_JSON}, }\"loss_decreased${2:+_$2}\": ${d}"
}
plot_loss "${LORA_DIR}"
gen --out "${AFTER}" --lora "${LORA_DIR}/lora.safetensors" || die "gen after 실패"
measure --data_root "${AFTER}" --list "${AFTER}/list.csv" --out "${AFTER}/${JC}" || die "JEPA after 실패"
if [[ "${REWARD}" == contrastive ]]; then
  measure --data_root "${AFTER}" --list "${AFTER}/list.csv" --out "${AFTER}/jepa_shuffle" --transform shuffle || die "JEPA after shuffle 실패"
  SHUF_A=(--before_shuffle "${RES_DIR}/jepa_before_shuffle/scores.jsonl" --after_shuffle "${AFTER}/jepa_shuffle/scores.jsonl")
fi
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.report --list "${BEFORE}/list.csv" --before "${BEFORE}/${JC}/scores.jsonl" \
    --after "${AFTER}/${JC}/scores.jsonl" "${SHUF_A[@]}" --after_list "${AFTER}/list.csv" --out_dir "${RES_DIR}" || die "report 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${RES_DIR}/before_after.json"
K=score; [[ "${REWARD}" == contrastive ]] && K=contrastive_reward
out=$(env PYTHONPATH="${ROOT}" "${PY}" -c "from utils_local.jepa_reward.report import verdict_cli; verdict_cli()" "${J}" "${K}" "${SIGN}") \
  || die "판정 계산 실패 (${J})"
IFS=$'\t' read -r v msg <<< "${out}"
[[ -n "${v}" ]] || die "판정이 비어 있음 (${J})"
finish "${v}" "$(cat "${J}")" "${msg} (B2 판정이 '예' 가 아니면 FORCE 시험)" "${J}" "${RES_DIR}/before_after.csv" "${RES_DIR}/before_after.png" "${LORA_DIR}"
[[ "${v}" == "판단 불가" ]] && exit 6
exit 0
