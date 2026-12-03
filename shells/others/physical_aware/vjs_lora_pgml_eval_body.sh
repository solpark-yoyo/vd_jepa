#!/bin/bash
# B5 몸통 (online·offline 공통): VJS-LoRA (JEPA-SCORE reward-weighted LoRA, B3 code) 가 생성 video 를 바꾸는지 PGML 식 지표로.
#   vjs_lora_improves_pgml_metrics.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION 을 정하고 source. 값 (B5_*) 은 _cfg.sh.
#   ① 학습 생성 (train_gen: B5_TRAIN_PROMPTS × B5_N_SEEDS) ② JEPA-SCORE ③ reward → weights.csv (B3 reward.py, mode score)
#   ④ LoRA 학습 (lora/, B3 train.py) ⑤ 평가 생성 base·VJS-LoRA (eval/{base,vjs_lora}: B5_EVAL_PROMPTS × B5_EVAL_SEEDS, 같은 seed)
#   ⑥ JEPA-SCORE (두 판) ⑦ PGML 식 지표 (b5_metrics: LPMC·PGML translation, 움직임 크기, CLIP Temporal·text) ⑧ 짝 표·그림 (b5_compare)
#   폴더: workdir/<MODE>/physical_aware/B5/{train_gen/{videos,latents,emb,list.csv,gen_log.csv,jepa_<cond>/}, weights.{csv,json}, lora/,
#         eval/{base,vjs_lora}/{videos,…,jepa_<cond>/,pgml_<clip>_h<8>/{metrics.jsonl,condition.json}}, b5_{pairs.csv,table.csv,table.json,table.png},
#         stage_times.csv, B5.json, log/}
#   B5_DRAFT=1 (선택, 기본 0 = 위 그대로): ④' DRaFT K=1 LoRA (B3b draft.py; lora_draft/) 를 같은 학습 prompt 로 → eval/vjs_draft 생성·JEPA·지표
#     → b5_arms_{table.csv,table.json,table.png,pairs.csv} (base 대비 arm 별 vjs_rw·vjs_draft 짝 차이 + Δu_mag 보정 줄). 값은 _cfg.sh 의 B5_DRAFT_*.
#     B5_DRAFT_STOP_AFTER=n = draft n step 뒤 멈춤 (resume 시험).
#   이어 하기: 단계마다 python 이 끝난 단위 (video, step) 를 건너뜀 → 같은 명령을 다시 실행. 평가 prompt 는 학습 prompt 와 겹치면 멈춤.
#   GPU 단계는 GPU_LOCK (파일) 이 있으면 flock 으로 잡고 돈다 (공용 4090 에서 다른 주제와 번갈아).
#   LORA_ALGO (기본 2) = train.py·draft.py --algo (2 = 2026-11-17 Codex r1 수정판, 1 = 옛 판 재현). 옛 판 lora/·lora_draft/ 에 2 로 돌리면
#     학습 code 가 "다른 설정" 으로 멈춤 (섞지 않음). gen 은 gen_conf.json (생성 조건·LoRA sha) 이 다르면 멈춤.
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
export PYTHONDONTWRITEBYTECODE=1              # DRY_RUN 의 prompt 겹침 확인 import 도 __pycache__ 를 만들지 않게
need_ori
# 1. [Parser]
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
[[ -f "${WAN}/model_index.json" || "${DRY_RUN}" == 1 ]] || die "Wan2.2-TI2V-5B 없음: ${WAN} (WAN_CKPT=…)" 3
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -f "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음: ${JM} (MODEL_KEY=…)" 3
TP="${B5_TRAIN_PROMPTS:-${ROOT}/examples/assets/physical_aware/b5_train_prompts.txt}"
EP="${B5_EVAL_PROMPTS:-${ROOT}/examples/assets/physical_aware/b5_eval_prompts.csv}"
TG="${RES_DIR}/train_gen"; LORA_DIR="${RES_DIR}/lora"; EB="${RES_DIR}/eval/base"; EL="${RES_DIR}/eval/vjs_lora"
JC="jepa_T=${B5_JT}_stride=${B5_JSTRIDE}"
# PGML 식 지표 폴더 = CLIP 마다 따로 (2026-11-17: EvalCrafter CLIP ViT-B/32 로 바꿈; lora_loss_arms_body.sh 와 같은 이름 규칙): pgml_<CLIP 이름>_h<경로·이름 sha256 앞 8>/.
#   예전 ViT-L/14 결과 (eval/<arm>/pgml_metrics/) 는 그대로 남고 새 CLIP 은 새 폴더에 잼 (b5_metrics condition.json 이 섞임을 막음).
#   b5_table.* 는 지금 B5_CLIP_MODEL 의 지표로 다시 만들어짐.
CLIP_TAG="$(basename "${B5_CLIP_MODEL}" | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_' | cut -c1-40)_h$(printf '%s' "${B5_CLIP_MODEL}" | sha256sum | cut -c1-8)"
MET="pgml_${CLIP_TAG}/metrics.jsonl"
SIGN=$("${PY}" -c "import json,sys;r=json.load(open(sys.argv[1])).get('reward_sign',0);print(r if r else 1)" "${RES_ROOT}/B2/B2_detail.json" 2>/dev/null || echo 1)
# 학습·평가 prompt 가 겹치지 않는지 (문장 비교, 대소문자·앞뒤 공백 무시)
ov=$(PYTHONPATH="${ROOT}" "${PY}" - "${TP}" "${EP}" <<'PY'
import sys
from utils_local.jepa_reward.gen import read_prompts
a = {p.strip().lower() for _, p in read_prompts(sys.argv[1])}; b = {p.strip().lower() for _, p in read_prompts(sys.argv[2])}
print(len(a & b))
PY
) || die "prompt 파일을 못 읽음: ${TP} ${EP}" 3
[[ "${ov}" == 0 ]] || die "학습·평가 prompt 가 ${ov} 개 겹침 (${TP} / ${EP})" 3
echo "[${TODO_ID}] (${MODE}) train=${B5_LIMIT_PROMPTS/#0/all}×${B5_N_SEEDS} eval=${B5_EVAL_LIMIT/#0/all}×${B5_EVAL_SEEDS} (seed0 ${B5_EVAL_SEED0}) H=${B5_GEN_H} W=${B5_GEN_W} T=${B5_GEN_T} nfe=${B5_NFE} GEN_BATCH=${B5_GEN_BATCH} | LoRA steps=${B5_STEPS} batch=${B5_TRAIN_BATCH} rank=${B5_RANK} lr=${B5_LR} beta=${B5_BETA} | JEPA T=${B5_JT} stride=${B5_JSTRIDE} BATCH=${B5_JBATCH} | metrics clip=${B5_CLIP_MODEL:-none} batch=${B5_MET_BATCH} | sign=${SIGN}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${NICE:+nice -n "${NICE}"} "${PY}")
ST="${RES_DIR}/stage_times.csv"
# stage <이름> <명령…>: 명령의 wall 시간 (model load 포함, flock 대기 제외 못 함) 을 stage_times.csv 에 한 줄. rc 75 (GPU 양보) 는 '중단' 으로 멈춤
stage() {
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  return ${rc}
}
gen() { stage "$1" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --H "${B5_GEN_H}" --W "${B5_GEN_W}" --T "${B5_GEN_T}" --nfe "${B5_NFE}" \
          --batch_size "${B5_GEN_BATCH}" --rank "${B5_RANK}" --cpu_offload "${CPU_OFFLOAD:-1}" "${@:2}"; }
measure() { stage "$1" gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B5_JT}" --stride "${B5_JSTRIDE}" --window center \
              --batch_size "${B5_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "$2" --list "$2/list.csv" --out "$2/${JC}"; }
metrics() { stage "$1" gpu "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "$2" --out "$2/${MET}" --max_frames "${B5_GEN_T}" \
              --clip_model "${B5_CLIP_MODEL}" --batch_size "${B5_MET_BATCH}"; }
# loss 곡선 (CPU; vjs_reward_lora_body.sh·vjs_draft_lora_body.sh 와 같은 helper): lora 폴더와 이 TODO 결과 폴더에 loss_curve_<arm>.{png,json}; png 가 train_log 보다 새 것이면 건너뜀
plot_loss() {  # plot_loss <lora 폴더> [arm]
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.plot_loss --log "$1" ${2:+--arm "$2"} --id "${TODO_ID}" \
      --name "${TODO_NAME}" --copy_to "${RES_DIR}" || echo "[${TODO_ID}] loss 곡선 건너뜀"
  [[ "${DRY_RUN}" == 1 ]] && return 0
  local d; d=$("${PY}" -c "import json,sys;v=json.load(open(sys.argv[1])).get('loss_decreased');print('null' if v is None else str(v).lower())" \
      "${RES_DIR}/loss_curve${2:+_$2}.json" 2>/dev/null || echo null)
  EXTRA_JSON="${EXTRA_JSON:+${EXTRA_JSON}, }\"loss_decreased${2:+_$2}\": ${d}"
}
# 2. [Run]
gen gen_train --prompts "${TP}" --limit_prompts "${B5_LIMIT_PROMPTS:-0}" --n_seeds "${B5_N_SEEDS}" --seed0 "${B5_SEED0:-0}" --out "${TG}" || die "학습 생성 실패"
measure jepa_train "${TG}" || die "학습 video JEPA-SCORE 실패"
stage reward env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.reward --list "${TG}/list.csv" --scores "${TG}/${JC}/scores.jsonl" \
    --mode score --beta "${B5_BETA}" --sign "${SIGN}" --out "${RES_DIR}/weights.csv" || die "reward 실패"
stage train gpu "${PYE[@]}" -m utils_local.jepa_reward.train --ckpt "${WAN}" --gen_dir "${TG}" --weights "${RES_DIR}/weights.csv" --out "${LORA_DIR}" \
    --steps "${B5_STEPS}" --batch_size "${B5_TRAIN_BATCH}" --lr "${B5_LR}" --rank "${B5_RANK}" --seed "${TRAIN_SEED:-0}" --stop_after "${STOP_AFTER:-0}" \
    --algo "${LORA_ALGO:-2}" || die "LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
if [[ "${DRY_RUN}" != 1 && ! -f "${LORA_DIR}/lora.safetensors" ]]; then   # STOP_AFTER 로 멈춘 경우
  finish "중단" null "LoRA 학습이 step $(tail -1 "${LORA_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (STOP_AFTER; 같은 명령으로 이어서)" "${LORA_DIR}"
  exit 130
fi
plot_loss "${LORA_DIR}" vjs_lora
DRAFT_DIR="${RES_DIR}/lora_draft"; ED="${RES_DIR}/eval/vjs_draft"
if [[ "${B5_DRAFT:-0}" == 1 ]]; then   # 선택: DRaFT K=1 (JEPA-SCORE 근사 S_k 를 LoRA 로 직접 역전파; B3b 와 같은 code)
  echo "[${TODO_ID}] B5_DRAFT=1: DRaFT steps=${B5_DRAFT_STEPS} batch=${B5_DRAFT_BATCH} k=${B5_DRAFT_K} p=${B5_DRAFT_P} q=${B5_DRAFT_Q} lr=${B5_DRAFT_LR} offload=${B5_DRAFT_OFFLOAD} sign=${SIGN}" | tee -a "${LOG}"
  stage train_draft gpu env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PYE[@]}" -m utils_local.jepa_reward.draft --ckpt "${WAN}" --vjepa "${JM}" \
      --prompts "${TP}" --limit_prompts "${B5_LIMIT_PROMPTS:-0}" --out "${DRAFT_DIR}" --n_seeds "${B5_N_SEEDS}" --seed0 "${B5_SEED0:-0}" \
      --steps "${B5_DRAFT_STEPS}" --batch_size "${B5_DRAFT_BATCH}" --lr "${B5_DRAFT_LR}" --rank "${B5_RANK}" --H "${B5_GEN_H}" --W "${B5_GEN_W}" \
      --T "${B5_GEN_T}" --nfe "${B5_NFE}" --k "${B5_DRAFT_K}" --p "${B5_DRAFT_P}" --q "${B5_DRAFT_Q}" --sign "${SIGN}" --jepa_T "${B5_JT}" \
      --jepa_stride "${B5_JSTRIDE}" --offload_transformer "${B5_DRAFT_OFFLOAD}" --stop_after "${B5_DRAFT_STOP_AFTER:-0}" \
      --algo "${LORA_ALGO:-2}" || die "DRaFT LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
  if [[ "${DRY_RUN}" != 1 && ! -f "${DRAFT_DIR}/lora.safetensors" ]]; then
    finish "중단" null "DRaFT 학습이 step $(tail -1 "${DRAFT_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B5_DRAFT_STOP_AFTER; 같은 명령으로 이어서)" "${DRAFT_DIR}"
    exit 130
  fi
  plot_loss "${DRAFT_DIR}" vjs_draft
fi
EV=(--prompts "${EP}" --limit_prompts "${B5_EVAL_LIMIT:-0}" --n_seeds "${B5_EVAL_SEEDS}" --seed0 "${B5_EVAL_SEED0}")
gen gen_eval_base "${EV[@]}" --out "${EB}" || die "평가 생성 (base) 실패"
gen gen_eval_lora "${EV[@]}" --out "${EL}" --lora "${LORA_DIR}/lora.safetensors" || die "평가 생성 (VJS-LoRA) 실패"
measure jepa_eval_base "${EB}" || die "JEPA-SCORE (base) 실패"
measure jepa_eval_lora "${EL}" || die "JEPA-SCORE (VJS-LoRA) 실패"
metrics metrics_base "${EB}" || die "PGML 식 지표 (base) 실패"
metrics metrics_lora "${EL}" || die "PGML 식 지표 (VJS-LoRA) 실패"
stage compare env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b5_compare --base "${EB}" --lora "${EL}" --jepa_sub "${JC}" \
    --metrics_sub "${MET}" --out_dir "${RES_DIR}" --jepa_sign "${SIGN}" --max_frames "${B5_GEN_T}" || die "짝 비교 실패"
if [[ "${B5_DRAFT:-0}" == 1 ]]; then
  gen gen_eval_draft "${EV[@]}" --out "${ED}" --lora "${DRAFT_DIR}/lora.safetensors" || die "평가 생성 (VJS-DRaFT) 실패"
  measure jepa_eval_draft "${ED}" || die "JEPA-SCORE (VJS-DRaFT) 실패"
  metrics metrics_draft "${ED}" || die "PGML 식 지표 (VJS-DRaFT) 실패"
  stage compare_arms env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b5_arms --base "${EB}" --arm "vjs_rw=${EL}" --arm "vjs_draft=${ED}" \
      --jepa_sub "${JC}" --metrics_sub "${MET}" --out_dir "${RES_DIR}" --jepa_sign "${SIGN}" --max_frames "${B5_GEN_T}" || die "arm 비교 실패"
fi
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${RES_DIR}/b5_table.json"
out=$("${PY}" - "${J}" "${B5_CLIP_MODEL}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); m = r["metrics"]; sig = r["sign_p_lt_0.05"]
# Codex r1: CLIP 을 요청했는데 CLIP 지표 짝이 없으면 (CLIP 불러오기 실패) 부호 유의 지표가 없을 때 "아니오" 대신 "판단 불가"
miss = [k for k in (("clip_temp", "clip_text") if sys.argv[2] else ()) if not (m.get(k) or {}).get("n")]
f = lambda s: f"{s['mean_diff']:+.3g} ({s['n_up']}↑{s['n_down']}↓ p={s['sign_p']:.3g})" if s["mean_diff"] is not None and s["sign_p"] is not None else "n/a"
px = r["pix_l1"]["mean"]
nm = max((s.get("n") or 0) for s in m.values()) if m else 0       # 측정값이 실제로 있는 짝 수 (모든 지표 0 이면 판단 불가)
v = "예" if sig else ("판단 불가" if not r["n_pairs"] or nm == 0 or miss else "아니오")
print(v + "\t" + f"짝 {r['n_pairs']}: " + "; ".join(f"{m[k]['name'] if 'name' in m[k] else k} {f(m[k])}" for k in m)
      + ("; pix_l1 없음" if px is None else f"; pix_l1 평균 {px:.4f}") + (f"; 부호 p<0.05: {', '.join(sig)}" if sig else "; 부호 p<0.05 지표 없음")
      + (f"; 요청한 CLIP 지표 없음: {', '.join(miss)}" if miss else ""))
PY
) || die "판정 요약 실패 (${J})"
IFS=$'\t' read -r v msg <<< "${out}"
[[ -n "${v}" ]] || die "판정이 비어 있음 (${J})"
ARMS=()
if [[ "${B5_DRAFT:-0}" == 1 ]]; then
  ARMS=("${RES_DIR}/b5_arms_table.json" "${RES_DIR}/b5_arms_table.csv" "${RES_DIR}/b5_arms_table.png" "${DRAFT_DIR}")
  am=$("${PY}" -c "import json,sys;a=json.load(open(sys.argv[1]))['arms']['vjs_draft'];print('vjs_draft 부호 p<0.05:',', '.join(a['sign_p_lt_0.05']) or '없음','/ u_mag 보정 p<0.05:',', '.join(a['adj_p_lt_0.05']) or '없음')" "${RES_DIR}/b5_arms_table.json") \
    || die "arm 요약 실패 (${RES_DIR}/b5_arms_table.json)"
  msg+=" | ${am}"
fi
finish "${v}" "$(cat "${J}")" "${msg}" "${ARMS[@]}" "${J}" "${RES_DIR}/b5_table.csv" "${RES_DIR}/b5_pairs.csv" "${RES_DIR}/b5_table.png" "${LORA_DIR}" "${ST}"
[[ "${v}" == "판단 불가" ]] && exit 6
exit 0
