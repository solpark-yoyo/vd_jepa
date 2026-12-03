#!/bin/bash
# 자리: shells/others/check/cogvideox_backend_smoke.sh (2026-11-20 online/physical_aware·online/exp_add 에서 옮김, 확인용; 결과 workdir/_analysis/physical_aware/B16_smoke/)
# B16_smoke: CogVideoX-5B backend (lora_train --backbone cogvideox) 가 4090 에서 학습 data → LoRA 학습 (+ 이어 하기) → LoRA 생성까지 도는지
# =====================================================================================================
# Exp: B16_smoke (online) 학습 clip 2 개 (b3c_train_clips.csv 앞 2) 를 공식 frame 규칙으로 <H>×<W>×<T> latent (cogvideox prep) →
#      (해상도는 owner 허락으로 공식 480×720×49 보다 낮춘 288×432×25 = 2:3 비·8N+1 frame·repa ds 3 가능; B16_H/W/T 로 바꿈 → 폴더 이름에 들어감)
#      base loss (VideoREPA 공식 v-prediction DDPM 목표) LoRA r 128 · alpha 64, 2 step · batch 1 → 같은 LoRA 로 prompt 1 개 생성 (gen.py --backbone cogvideox, 4 step)
# 목적: code 가 결과 파일까지 도는지 (수치 판정 없음). 이어 하기 확인 = B16_STOP_AFTER=1 로 1 step 뒤 멈춘 다음 같은 명령 (B16_STOP_AFTER=0) 으로 다시.
# 판정 기준: 없음 (돌면 "완료"; loss 유한·LoRA 파일·영상이 생김)
# 선행: 없음 (ckpt/original_ckpt/ours/CogVideoX-5b)
# Run:     bash shells/others/check/cogvideox_backend_smoke.sh   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 결과:    workdir/_analysis/physical_aware/B16_smoke/<H>x<W>x<T>/{results/<arm>/<pid>_s<seed>.mp4, eval/B16_smoke.json, record/{latents/, base/<hp>/train_log.csv, gen/base/<hp>/, log/B16_smoke.log}}
#          LoRA ckpt/lora_ckpt/ours/CogVideoX-5b/base/B16_smoke/<hp>/seed=<S>/pytorch_lora_weights.safetensors
# Env:     4090 공용, conda env vd, GPU 단계는 flock ${GPU_LOCK} (기본 ~/tmp/gpu4090.lock)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../_exp.sh" || exit 2; DRY_RUN="${DRY_RUN:-0}"
export PYTHONNOUSERSITE=1
[[ -w "${TMPDIR:-/tmp}" ]] || export TMPDIR="${HOME}/tmp"
PY="${B_PYTHON:-${PY}}"
# 1. [Parser] — 값과 폴더 조립 (여기 한 곳)
BASE="${B16_BASE:-${ROOT}/ckpt/original_ckpt/ours/CogVideoX-5b}"; BASE_NAME="$(basename "${BASE}")"
CLIPS="${B16_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
NCLIP="${B16_CLIPS:-2}"; H="${B16_H:-288}"; W="${B16_W:-432}"; T="${B16_T:-25}"     # online 낮춘 해상도 (cogvideox.ONLINE_DEFAULTS)
(( H % 16 == 0 && W % 16 == 0 && (T - 1) % 8 == 0 )) || { echo "[B16_smoke] H·W 는 16 의 배수, T = 8N+1 (지금 ${H}×${W}×${T})" >&2; exit 2; }
STEPS="${B16_STEPS:-3}";   # 3: DeepSpeed WarmupDecayLR 은 처음 두 update 의 lr 이 0 → 3 번째에서 LoRA 가 실제로 바뀌는지 봄 (Codex optim r1)
 BATCH="${B16_BATCH:-1}"; RANK="${B16_RANK:-128}"; ALPHA="${B16_ALPHA:-64}"; LR="${B16_LR:-1e-4}"; SEED="${B16_SEED:-0}"
COG_OPTIM="${B16_COG_OPTIM:-videorepa}"; WARMUP="${B16_WARMUP:-2}"     # smoke 는 warmup 2 (3 번째 step lr = 최대); 본 실험은 공식 100     # owner 2026-11-17: 공식 VideoREPA optimizer (AdamW wd 1e-4 β (0.9,0.95) + WarmupDecayLR)
PREP_BATCH="${B16_PREP_BATCH:-1}"; GEN_NFE="${B16_GEN_NFE:-4}"; GEN_BATCH="${B16_GEN_BATCH:-1}"; GEN="${B16_GEN:-1}"
GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"
source "${ROOT}/shells/others/_paths.sh"
OUT="$(wd_analysis "${TODO_ID}")/${H}x${W}x${T}" || exit 2       # 해상도마다 따로 (공식 해상도 결과와 섞이지 않게)
RESULTS_DIR="${OUT}/results"; EVAL_DIR="${OUT}/eval"; RECORD_DIR="${OUT}/record"
DATA="${RECORD_DIR}/latents/cogvideox_${H}x${W}_T=${T}_clips${NCLIP}_csv$(sha256sum "${CLIPS}" 2>/dev/null | cut -c1-8)"   # csv 마다 따로 (Codex r4)
fsha() { if [[ -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
HP_TXT="$(printf '%s\n' "loss=base" "backbone=cogvideox" "H=${H}" "W=${W}" "T=${T}" "clips=${NCLIP}" "clips_csv=$(fsha "${CLIPS}")" "steps=${STEPS}" \
  "batch=${BATCH}" "rank=${RANK}" "alpha=${ALPHA}" "lr=${LR}" "optim=${COG_OPTIM} warmup=${WARMUP} beta2=0.999" "base=${BASE}" "data=${DATA}")"
HP="r${RANK}_a${ALPHA}_lr${LR}_bs${BATCH}_steps${STEPS}_clips${NCLIP}_${H}x${W}x${T}_t$(printf '%s\n' "${HP_TXT}" | sha256sum | cut -c1-8)"
RUN_ID="${HP}/seed=${SEED}"                                  # 기록·생성 폴더 (설정·seed 마다 따로; Codex r2)
LORA_DIR="${ROOT}/ckpt/lora_ckpt/ours/${BASE_NAME}/base/${TODO_ID}/${HP}/seed=${SEED}"
LOG="${RECORD_DIR}/log/${TODO_ID}.log"; RES_JSON="${EVAL_DIR}/${TODO_ID}.json"
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null || mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}/log"
T0=$(date +%s)
finish() {   # finish <완료|실패|중단> <요약>
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN: 결과 안 씀"; return 0; }
  "${PY}" -c "import json,sys;a=sys.argv[1:];f=open(a[6],'w',encoding='utf-8');json.dump(dict(todo=a[0],name='CogVideoX backend smoke',verdict=a[1],summary=a[2],wall_sec=int(a[3]),lora_dir=a[4],time=a[5]),f,ensure_ascii=False);f.write(chr(10));f.close()" \
    "${TODO_ID}" "$1" "$2" "$(( $(date +%s) - T0 ))" "${LORA_DIR#"${ROOT}"/}" "$(date -u +%FT%TZ)" "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}" \
    || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패 (${RES_JSON})" >&2; exit 1; }
  echo "[${TODO_ID}] $1: $2 → ${RES_JSON#"${ROOT}"/}"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "$1"; exit "${2:-1}"; }
run() {   # 명령을 뒤에서 돌리고 wait; python 이 신호로 멈추면 (130·143) "중단" 으로 기록하고 그 코드로 끝냄
  echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0
  "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$! rc; wait "${pid}"; rc=$?
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" "신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서): $1 $2 $3"; exit "${rc}"; fi
  return ${rc}
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
gpu() { if [[ -n "${GPU_LOCK}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 "${PY}")
echo "[${TODO_ID}] base=${BASE} clips=${NCLIP} ${H}×${W}×${T} steps=${STEPS} batch=${BATCH} r=${RANK} a=${ALPHA} lr=${LR} seed=${SEED} | lora=${LORA_DIR} | out=${OUT}" | tee -a "${LOG}"
[[ -f "${BASE}/model_index.json" || "${DRY_RUN}" == 1 ]] || die "바탕 모델 없음: ${BASE}" 3
[[ "${DRY_RUN}" == 1 ]] || printf '%s\n' "${HP_TXT}" > "${RECORD_DIR}/train_settings.txt"
# 2. [Run]
run gpu "${PYE[@]}" -m utils_local.lora_train.cogvideox prep --ckpt "${BASE}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
    --limit "${NCLIP}" --H "${H}" --W "${W}" --T "${T}" --batch_size "${PREP_BATCH}" || die "학습 data (cogvideox prep) 실패"
run gpu "${PYE[@]}" -m utils_local.lora_train.train --backbone cogvideox --loss base --ckpt "${BASE}" --data "${DATA}" --out "${LORA_DIR}" \
    --steps "${STEPS}" --batch_size "${BATCH}" --lr "${LR}" --rank "${RANK}" --lora_alpha "${ALPHA}" --seed "${SEED}" --cog_optim "${COG_OPTIM}" --warmup_steps "${WARMUP}" \
    --stop_after "${B16_STOP_AFTER:-0}" --log_dir "${RECORD_DIR}/base/${RUN_ID}" || die "LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
if [[ "${DRY_RUN}" != 1 && ! -f "${LORA_DIR}/pytorch_lora_weights.safetensors" ]]; then
  finish "중단" "학습이 step $(tail -1 "${RECORD_DIR}/base/${RUN_ID}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B16_STOP_AFTER; 같은 명령으로 이어서)"; exit 130
fi
if [[ "${GEN}" == 1 ]]; then
  PR="${RECORD_DIR}/gen_prompts.txt"
  [[ "${DRY_RUN}" == 1 ]] || echo "A ball rolls down a wooden ramp and hits a stack of blocks." > "${PR}"
  run gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --backbone cogvideox --ckpt "${BASE}" --prompts "${PR}" --out "${RECORD_DIR}/gen/base/${RUN_ID}" \
      --n_seeds 1 --seed0 42 --H "${H}" --W "${W}" --T "${T}" --nfe "${GEN_NFE}" --batch_size "${GEN_BATCH}" \
      --lora "${LORA_DIR}/pytorch_lora_weights.safetensors" || die "LoRA 생성 실패"
  run mkdir -p "${RESULTS_DIR}/base/${RUN_ID}"
  if [[ "${DRY_RUN}" != 1 ]]; then
    n=0
    for f in "${RECORD_DIR}/gen/base/${RUN_ID}"/videos/*.mp4; do
      [[ -e "${f}" ]] || continue
      d="${RESULTS_DIR}/base/${RUN_ID}/$(basename "${f}")"        # 설정·seed 마다 따로 (Codex r4)
      { cp -p "${f}" "${d}.tmp" && mv -f "${d}.tmp" "${d}"; } || die "results 로 영상 복사 실패: ${f}"
      n=$((n + 1))
    done
    (( n > 0 )) || die "생성 영상이 없음: ${RECORD_DIR}/gen/base/${RUN_ID}/videos"
  fi
fi
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x x; exit 0; }
LB="$("${PY}" -c "import sys;from safetensors.torch import load_file;s=load_file(sys.argv[1]);print(max(float(v.abs().max()) for k,v in s.items() if 'lora_B' in k))" \
  "${LORA_DIR}/pytorch_lora_weights.safetensors")" || die "LoRA 읽기 실패"
"${PY}" -c "import sys;sys.exit(0 if float(sys.argv[1]) > 0 else 1)" "${LB}" || die "LoRA B 가 모두 0 (학습이 가중치를 바꾸지 않음; lr 일정 확인)"
msg="$(tail -n +2 "${RECORD_DIR}/base/${RUN_ID}/train_log.csv" | awk -F, '{sub(/\r$/, ""); printf "step %s t-sigma %s base %s peak %s MiB; ", $1, $3, $6, $13}')"
finish "완료" "max|lora_B| ${LB}; ${msg} LoRA $(du -h "${LORA_DIR}/pytorch_lora_weights.safetensors" | cut -f1); 영상 $(ls "${RESULTS_DIR}/base/${RUN_ID}" 2>/dev/null | wc -l) 개"
