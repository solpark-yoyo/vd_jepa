#!/bin/bash
# B3b 몸통 (online·offline 공통): JEPA-SCORE (js_gd 근사, rSVD top-k + envelope) 를 미분 가능한 loss 로 LoRA 에 직접 역전파 (DRaFT K=1).
#   B3 (reward-weighted, 미분 없음) 와 같은 prompt·seed·생성 설정·평가 → before/after 표가 B3 와 나란히 비교됨.
#   ① LoRA 학습 (utils_local/jepa_reward/draft.py; lora/) ② gen after (같은 prompt·seed + LoRA) ③ JEPA-SCORE after (정확, measure)
#   ④ before/after 표·그림 (before = B3/gen_before 와 그 JEPA-SCORE; 없으면 여기서 만듦)
#   값: MODE 별 기본 (아래), DRAFT_* 환경변수로 덮어씀. 생성·JEPA 값 (GEN_*, NFE, JT, JSTRIDE, BATCH, RANK, LR …) 은 _cfg.sh 의 B3 값과 같게.
#   LORA_ALGO (기본 2) = draft.py --algo (2 = 2026-11-17 수정판: 평가와 같은 center·JSTRIDE frame, clamp 미분, 반복 frame 합, scheduler σ,
#     seed 고정; 1 = 옛 판 재현). 옛 판 lora/ 에 2 로 돌리면 draft.py 가 멈춤 (섞지 않음). 판정 방향 = DRAFT_SIGN, 점수 누락 → 판단 불가 (exit 6).
#   gen: gen_conf.json (생성 조건·LoRA sha) 이 다르면 멈춤 → LoRA 를 다시 학습했으면 gen_after/ 를 옮긴 뒤 다시.
#   폴더: workdir/<MODE>/physical_aware/B3b/{lora/{train_log.csv,resume.pt,lora.safetensors}, gen_after/, before_after.{csv,json,png}, B3b.json, log/}
TODO_TITLE="JEPA-SCORE 를 LoRA 에 직접 역전파 (DRaFT K=1, js_gd 근사 gradient)"
TODO_CRITERION="예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)"
TODO_CRITERION+=" (판정식 report.verdict: sign·평균 delta > 0 · 개선 수 > 악화 수 · 양쪽 부호 p<0.05 · 점수 누락 없음; sign = DRAFT_SIGN=−1 이면 '오름' 대신 '내림')"
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
need_prev B2 must_yes                     # 조건부 (B3 와 같음). 시험은 FORCE=1
if [[ "${MODE}" == online ]]; then : "${DRAFT_STEPS:=2}" "${DRAFT_K:=3}" "${DRAFT_BATCH:=1}" "${DRAFT_OFFLOAD:=1}"
else : "${DRAFT_STEPS:=200}" "${DRAFT_K:=8}" "${DRAFT_BATCH:=1}" "${DRAFT_OFFLOAD:=0}"; fi
: "${DRAFT_LR:=${LR:-1e-4}}" "${DRAFT_P:=2}" "${DRAFT_Q:=1}" "${DRAFT_SIGN:=1}" "${DRAFT_STOP_AFTER:=0}"
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -f "${WAN}/model_index.json" || "${DRY_RUN}" == 1 ]] || die "Wan2.2-TI2V-5B 없음: ${WAN} (WAN_CKPT=…)" 3
[[ -f "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음: ${JM}" 3
PROMPTS="${PROMPTS:-${ROOT}/examples/assets/physical_aware/b3_prompts.txt}"
BEFORE="${RES_ROOT}/B3/gen_before"; AFTER="${RES_DIR}/gen_after"; LORA_DIR="${RES_DIR}/lora"; JC="jepa_T=${JT}_stride=${JSTRIDE}"
echo "[B3b] (${MODE}) prompts=${LIMIT_PROMPTS:-all}×${N_SEEDS} ${GEN_H}×${GEN_W}×${GEN_T} nfe=${NFE} | DRaFT K=1 steps=${DRAFT_STEPS} batch=${DRAFT_BATCH} k=${DRAFT_K} p=${DRAFT_P} q=${DRAFT_Q} sign=${DRAFT_SIGN} lr=${DRAFT_LR} rank=${RANK} offload=${DRAFT_OFFLOAD} | JEPA T=${JT} stride=${JSTRIDE}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
gen()     { run gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS}" --limit_prompts "${LIMIT_PROMPTS:-0}" \
              --n_seeds "${N_SEEDS}" --seed0 "${SEED0:-0}" --H "${GEN_H}" --W "${GEN_W}" --T "${GEN_T}" --nfe "${NFE}" \
              --batch_size "${GEN_BATCH}" --rank "${RANK}" --cpu_offload "${CPU_OFFLOAD}" "$@"; }
measure() { run gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${JT}" --stride "${JSTRIDE}" --window center \
              --batch_size "${BATCH}" --yield_gpu "${YIELD_GPU:-0}" "$@"; }
# 2. [Run]
gen --out "${BEFORE}" || die "gen before 실패"                                    # B3 가 이미 했으면 건너뜀
measure --data_root "${BEFORE}" --list "${BEFORE}/list.csv" --out "${BEFORE}/${JC}" || die "JEPA before 실패"
run gpu "${PYE[@]}" -m utils_local.jepa_reward.draft --ckpt "${WAN}" --vjepa "${JM}" --prompts "${PROMPTS}" --out "${LORA_DIR}" \
    --limit_prompts "${LIMIT_PROMPTS:-0}" --n_seeds "${N_SEEDS}" --seed0 "${SEED0:-0}" --steps "${DRAFT_STEPS}" --batch_size "${DRAFT_BATCH}" \
    --lr "${DRAFT_LR}" --rank "${RANK}" --H "${GEN_H}" --W "${GEN_W}" --T "${GEN_T}" --nfe "${NFE}" --k "${DRAFT_K}" --p "${DRAFT_P}" \
    --q "${DRAFT_Q}" --sign "${DRAFT_SIGN}" --jepa_T "${JT}" --jepa_stride "${JSTRIDE}" --offload_transformer "${DRAFT_OFFLOAD}" \
    --stop_after "${DRAFT_STOP_AFTER}" --algo "${LORA_ALGO:-2}" \
    || die "DRaFT 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
if [[ "${DRY_RUN}" != 1 && ! -f "${LORA_DIR}/lora.safetensors" ]]; then
  finish "중단" null "DRaFT 학습이 step $(tail -1 "${LORA_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (DRAFT_STOP_AFTER; 같은 명령으로 이어서)" "${LORA_DIR}"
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
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.report --list "${BEFORE}/list.csv" --before "${BEFORE}/${JC}/scores.jsonl" \
    --after "${AFTER}/${JC}/scores.jsonl" --after_list "${AFTER}/list.csv" --out_dir "${RES_DIR}" || die "report 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${RES_DIR}/before_after.json"
out=$(env PYTHONPATH="${ROOT}" "${PY}" -c "from utils_local.jepa_reward.report import verdict_cli; verdict_cli()" "${J}" score "${DRAFT_SIGN}") \
  || die "판정 계산 실패 (${J})"
IFS=$'\t' read -r v msg <<< "${out}"
[[ -n "${v}" ]] || die "판정이 비어 있음 (${J})"
finish "${v}" "$(cat "${J}")" "${msg} (B2 판정이 '예' 가 아니면 FORCE 시험)" "${J}" "${RES_DIR}/before_after.csv" "${RES_DIR}/before_after.png" "${LORA_DIR}"
[[ "${v}" == "판단 불가" ]] && exit 6
exit 0
