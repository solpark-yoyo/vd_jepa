#!/bin/bash
# =====================================================================================================
#  CogVideoX-5B 의 method 하나 (학습 → VideoREPA 공식 inference 생성 → VideoPhy): vjs_rw_temporal · lpmc_trans · pgml · pgml_trans · vjs_infonce · vjs_infonce_temporal
#  _front_cogvideox.sh 가 FRONT_METHOD·FRONT_MODE 를 정하고 source. base·videorepa·aprx_vjs·vjs_rw 는 B16 몸통 (값은 B16 과 같게 맞춤).
#  online 384×576×25 · clip 8 · 40 step / offline 공식 480×720×49 · clip 전체 · 200 step. LoRA r 128 · α 64, 공식 VideoREPA optimizer. SMOKE=1 = clip 4 · 3 step · prompt 1 개 · 생성 2 step.
#  VideoPhy-2·PhyGenBench 는 extra_benches_cogvideox.sh 가 자기 prompt 로 따로 생성해 평가. 끊기면 같은 명령 (끝난 단계는 건너뜀).
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TMPDIR="${TMPDIR:-${HOME}/tmp}"
M="${FRONT_METHOD:?}"; MODE="${FRONT_MODE:?}"; DRY_RUN="${DRY_RUN:-0}"; CK=CogVideoX-5b; SMK="${SMOKE:-0}"
declare -F pick_python > /dev/null || source "${ROOT:?}/shells/others/_common.sh"; PY="${B_PYTHON:-$(pick_python)}"; CKO="${ROOT:?}/ckpt/original_ckpt"; BASE="${CKO}/ours/${CK}"; JM="${MODEL_KEY:-${CKO}/vjepa2-vitl-fpc64-256}"; VP1="${CKO}/evaluator/phyeval/videocon_physics"
CLIPS_CSV="${CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
if [[ "${MODE}" == online ]]; then H="${H:-384}"; W="${W:-576}"; T="${T:-25}"; NCLIP="${CLIPS:-8}"; STEPS="${STEPS:-40}"; JT="${JT:-8}"; JS="${JS:-2}"; ES_D=vp10; OFFL=1
else H="${H:-480}"; W="${W:-720}"; T="${T:-49}"; NCLIP="${CLIPS:-all}"; STEPS="${STEPS:-200}"; JT="${JT:-16}"; JS="${JS:-3}"; ES_D=vp344; OFFL=1; fi
GEN_STEPS="${NFE:-50}"; ES="${EVAL_SET:-${ES_D}}"; SEED="${SEED:-0}"; LR="${LR:-1e-4}"; RANK="${RANK:-128}"; ALPHA="${ALPHA:-64}"; BETA2=0.999; EVAL_SEED="${EVAL_SEED:-42}"
WARMUP="${WARMUP:-$([[ "${MODE}" == offline ]] && echo 100 || echo $(( STEPS / 10 > 0 ? STEPS / 10 : 1 )))}"; LAM="${LAM:-0.1}"; NEG="${NEG:-0.1}"; BCL="${BATCH:-4}"; NNEG="${NNEG:-1}"; KP="${K:-1}"; TAU="${TAU:-0.1}"; BETA="${BETA:-1.0}"; RSIGN="${SIGN:-1}"
case "${ES}" in vp10) EP="${ROOT}/examples/assets/physical_aware/prompts_vp10.txt";; vp10first1) EP="${ROOT}/examples/assets/physical_aware/prompts_smoke1.txt";;
  vp344) EP="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt";; *) echo "[cog] EVAL_SET 은 vp10 · vp10first1 · vp344: ${ES}" >&2; exit 2;; esac
EP="${PROMPTS:-${EP}}"; [[ -f "${EP}" ]] || { echo "[cog] prompt 파일 없음: ${EP}" >&2; exit 3; }
LIMIT=0; [[ "${NCLIP}" == all ]] || LIMIT="${NCLIP}"
SETTING="$(wd_setting "${ES}" "${EVAL_SEED}" 1 "${H}x${W}x${T}")" || exit 2
[[ "${MODE}" == offline && "${GEN_STEPS}" != 50 ]] && SETTING+="_s${GEN_STEPS}"     # offline B16·벤치마크와 같은 폴더 규칙
TBS="${BATCH:-1}"     # 대규모 학습은 train_scale 이 BATCH=4 를 줌
KV=("res=${H}x${W}x${T}" "clips=${NCLIP}" "steps=${STEPS}" "lr=${LR}" "rank=${RANK}" "alpha=${ALPHA}" "warmup=${WARMUP}" "seed=${SEED}")
case "${M}" in
  pgml|pgml_trans|lpmc_trans) KV+=("lam=${LAM}" "batch=${TBS}"); case "${M}" in pgml) L=pgml_loss; LROOT="baselines/pgml/${CK}";; pgml_trans) L=pgml_trans_loss; LROOT="baselines/pgmltrans/${CK}";; *) L=ours_trans_loss; LROOT="ours/${CK}/${L}";; esac;;
  vjs_rw_temporal) KV+=("batch=${TBS}" "jT=${JT}" "js=${JS}" "beta=${BETA}" "sign=${RSIGN}" group=all); L=vjs_rw_contrastive; LROOT="ours/${CK}/${L}";;
  vjs_infonce|vjs_infonce_temporal) KV+=("lam=${LAM}" "neg=${NEG}" "batch=${BCL}" "nneg=${NNEG}" "K=${KP}" "tau=${TAU}"); L="${M}"; LROOT="ours/${CK}/${L}";;
  *) echo "[cog] 이 몸통에 없는 method: ${M}" >&2; exit 2;;
esac
MD="$(wd_method_dir "${CK}" "${M}" "${KV[@]}")" || exit 2; wd_set_dirs "${MD}" "${SETTING}" || exit 2
_dk() { dirname "$(wd_data "${CK}" "$1" x)"; }
CSV8="$(sha256sum "${CLIPS_CSV}" | cut -c1-8)"; DATA="${COG_DATA_DIR:-$(_dk latents)/cogvideox_${H}x${W}_T=${T}_clips${NCLIP}_csv${CSV8}}"; RW="$(_dk rw)/$(basename "${DATA}")_start_T${JT}s${JS}_trainT${T}"
HP="r${RANK}_a${ALPHA}_lr${LR}_steps${STEPS}_wu${WARMUP}_clips${NCLIP}_${H}x${W}x${T}_t$(printf '%s\n' "${KV[@]}" "${L}" "${CSV8}" | sha256sum | cut -c1-8)"
LD="${ROOT}/ckpt/lora_ckpt/${LROOT}/COG/${HP}/seed=${SEED}"
FFMPEG="${FFMPEG:-$(command -v ffmpeg || ls "${HOME}"/anaconda3/envs/*/bin/ffmpeg 2> /dev/null | head -1)}"; if [[ "${MODE}" == offline ]]; then GPU_LOCK="${GPU_LOCK-}"; else GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"; fi
echo "[cog] ${M} (${MODE}) → ${MD#"${ROOT}"/} | LoRA ${LD#"${ROOT}"/}"
run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@"; local rc=$?; [[ ${rc} == 0 ]] && return 0; [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[cog] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[cog] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
gpu() {
  if [[ "${DRY_RUN}" == 1 ]]; then run "$@"; return; fi
  ( if [[ "${MODE}" == online ]]; then source "$(wd_shell check/gpu_yield.sh)" || exit 3; gpu_yield || exit 1; fi
    if [[ -n "${GPU_LOCK}" ]]; then exec 9>> "${GPU_LOCK}"; flock 9 || exit 1; fi; "$@" 9>&- ); local rc=$?
  [[ ${rc} == 0 ]] || { [[ ${rc} == 130 || ${rc} == 143 ]] && { echo "[cog] 중단 (같은 명령으로 이어서)"; exit 130; }; echo "[cog] 실패 (exit ${rc}): $*" >&2; exit "${rc}"; }
}
PE=(env PYTHONPATH="${ROOT}" PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}"); PC=(env PYTHONPATH="${ROOT}" CUDA_VISIBLE_DEVICES= "${PY}")
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TRAIN_RECORD_DIR}" "${RECORD_DIR}" "${RESULTS_DIR}"
if [[ "${DRY_RUN}" != 1 && -f "${TRAIN_RECORD_DIR}/train_settings.txt" ]] && ! grep -qxF "lora_dir=${LD}" "${TRAIN_RECORD_DIR}/train_settings.txt"; then
  echo "[cog] ${TRAIN_RECORD_DIR#"${ROOT}"/} 에 다른 학습 조건의 결과가 있음 (섞지 않고 멈춤)" >&2; exit 2
fi
gpu "${PE[@]}" -m utils_local.lora_train.cogvideox prep --ckpt "${BASE}" --clips "${CLIPS_CSV}" --root "${ROOT}" --out "${DATA}" --limit "${LIMIT}" --H "${H}" --W "${W}" --T "${T}" --batch_size 1
COMMON=(${TRAIN_EXTRA:-} --ckpt "${BASE}" --backbone cogvideox --data "${DATA}" --out "${LD}" --steps "${STEPS}" --lr "${LR}" --rank "${RANK}" --lora_alpha "${ALPHA}" --seed "${SEED}" --warmup_steps "${WARMUP}" --cog_beta2 "${BETA2}"
        --stop_after "${STOP_AFTER:-0}" --log_dir "${TRAIN_RECORD_DIR}")
if [[ "${M}" == vjs_rw_temporal || "${M}" == vjs_infonce* ]]; then    # 학습 clip (실제 영상) 의 VJS 와 frame shuffle VJS
  if [[ "${COG_RW_READY:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then   # 앞 단계의 측정이 끝나 있어야 함 (여기서는 읽기만)
    for f in "${RW}/list.csv" "${RW}/vjs/scores.jsonl" "${RW}/vjs_shuffle/scores.jsonl"; do [[ -s "${f}" ]] || { echo "[cog] 학습 clip VJS 측정이 없음: ${f} (COG_RW_READY=0 으로 먼저 측정)" >&2; exit 3; }; done
  fi
  [[ "${COG_RW_READY:-0}" == 1 ]] || run "${PC[@]}" -m utils_local.lora_train.rw_weights list --data "${DATA}" --clips "${CLIPS_CSV}" --group all --out "${RW}/list.csv"
  RWM=("${PE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${JT}" --stride "${JS}" --train_T "${T}" --window start --batch_size 1 --yield_gpu 0 --data_root "${ROOT}" --list "${RW}/list.csv" --save_emb 0)
  rw_m() {   # rw_m <out> [인자…]: COG_RW_SHARDS="0 1 2 3" 이면 GPU 마다 나눠 재고 합침. COG_RW_READY=1 이면 이미 잰 것을 읽기만
    local out="$1"; shift
    [[ "${COG_RW_READY:-0}" == 1 ]] && return 0
    if [[ -z "${COG_RW_SHARDS:-}" || "${DRY_RUN}" == 1 ]]; then   # 앞서 GPU 여러 장으로 재다 끊겼어도 합본을 만듦
      gpu "${RWM[@]}" "$@" --out "${out}" || { echo "[cog] VJS 측정 실패" >&2; exit 1; }
      if [[ "${DRY_RUN}" != 1 ]] && compgen -G "${out}/scores_s*of*.jsonl" > /dev/null; then
        run env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY}" -m utils_local.jepa_score.merge_scores --dir "${out}" --list "${RW}/list.csv" || { echo "[cog] VJS 합본 실패" >&2; exit 1; }
      fi
      return 0
    fi
    source "$(wd_shell common/physical_aware/_rw_shards.sh)" && rw_shards "${COG_RW_SHARDS}" "${out}" "${RW}/list.csv" "${PY}" "${RWM[@]}" "$@" || { echo "[cog] VJS 측정 실패" >&2; exit 1; }
  }
  rw_m "${RW}/vjs"
  rw_m "${RW}/vjs_shuffle" --transform shuffle
  [[ "${COG_RW_ONLY:-0}" == 1 ]] && { echo "[Done] 학습 clip VJS 측정 (COG_RW_ONLY=1)"; exit 0; }
fi
case "${M}" in
  pgml|pgml_trans|lpmc_trans) gpu "${PE[@]}" -m utils_local.lora_train.train --loss "${L}" "${COMMON[@]}" --batch_size "${TBS}" --cog_optim videorepa --lambda_mode sched --lambda0 "${LAM}";;
  vjs_rw_temporal)
    run "${PC[@]}" -m utils_local.lora_train.rw_weights weights --list "${RW}/list.csv" --scores "${RW}/vjs/scores.jsonl" --scores_shuffle "${RW}/vjs_shuffle/scores.jsonl" --mode contrastive --beta "${BETA}" --sign "${RSIGN}" --out "${RW}/weights_contrastive_b${BETA}_s${RSIGN}.csv"
    gpu "${PE[@]}" -m utils_local.lora_train.train --loss "${L}" "${COMMON[@]}" --batch_size "${TBS}" --cog_optim videorepa --rw_weights "${RW}/weights_contrastive_b${BETA}_s${RSIGN}.csv";;
  vjs_infonce*)
    X=(); KIND=vjs; [[ "${M}" == vjs_infonce_temporal ]] && { X=(--scores_shuffle "${RW}/vjs_shuffle/scores.jsonl"); KIND=temporal; }
    N="$( [[ "${NCLIP}" == all ]] && "${PY}" -c "import csv,sys;print(len(list(csv.DictReader(open(sys.argv[1])))))" "${CLIPS_CSV}" || echo "${NCLIP}")"
    SP="${RECORD_DIR}/split_${KIND}_q${NEG}.csv"
    run "${PC[@]}" -m utils_local.physical_aware.b18_report split --list "${RW}/list.csv" --scores "${RW}/vjs/scores.jsonl" "${X[@]}" --neg_q "${NEG}" --expect_clips "${CLIPS_CSV}" --expect_n "${N}" --expect_T "${JT}" --expect_stride "${JS}" --out "${SP}"
    gpu "${PE[@]}" -m utils_local.physical_aware.b18_train --loss "${L}" "${COMMON[@]}" --split "${SP}" --expect_clips "${CLIPS_CSV}" --expect_n "${N}" --vjepa "${JM}" --batch_clips "${BCL}" --n_neg_batch "${NNEG}" --n_pos "${KP}" --tau "${TAU}" \
        --lambda_mode gradnorm --lambda0 "${LAM}" --jepa_T "${JT}" --jepa_stride "${JS}" --offload_transformer "${OFFL}";;
esac
if [[ "${DRY_RUN}" != 1 && ! -f "${LD}/pytorch_lora_weights.safetensors" ]]; then echo "[cog] 학습이 끝나지 않음 (STOP_AFTER; 같은 명령으로 이어서)"; exit 130; fi
[[ "${DRY_RUN}" == 1 ]] || { { printf '%s\n' "loss=${L}" "${KV[@]}"; echo "lora_dir=${LD}"; } > "${TRAIN_RECORD_DIR}/train_settings.txt.tmp" && mv "${TRAIN_RECORD_DIR}/train_settings.txt.tmp" "${TRAIN_RECORD_DIR}/train_settings.txt"; }
gpu "${PE[@]}" -m utils_local.physbench.vrepa_gen gen --model_path "${BASE}" --lora_path "${LD}" --lora_alpha "${ALPHA}" --lora_rank "${RANK}" --prompts "${EP}" --limit 0 --seed "${EVAL_SEED}" --height "${H}" --width "${W}" --num_frames "${T}" \
    --steps "${GEN_STEPS}" --batch_size 1 --offload "$([[ "${MODE}" == offline ]] && echo none || echo model)" --encoder ffmpeg --ffmpeg "${FFMPEG}" --out_videos "${RESULTS_DIR}" --record_dir "${RECORD_DIR}"
gpu "${PE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${RECORD_DIR}/videophy" --batch_size 4
echo "[Done] ${M}_cogvideox ${SETTING}"
