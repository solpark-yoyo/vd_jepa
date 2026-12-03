#!/bin/bash
# B12 몸통 (online·offline 공통): VJS-DPO LoRA. vjs_dpo_lora_improves_phys.sh 가 TODO_ID·TODO_NAME·TODO_TITLE·TODO_CRITERION·B12_* 를 정하고 source.
#   선행 (조건부): B11 (VJS 짝 판정 타당성) 의 workdir/_analysis/physical_aware/B11/eval/B11.json 판정이 '예' 가 아니면 멈춤 (exit 5).
#     FORCE=1 = 이 검사를 건너뜀 (code 시험용; 판정 해석 불가). B11 판정은 B12.json 의 b11_verdict 에 항상 남김.
#   ① 선호 짝 (b12_pairs build): B11 생성 pool (prompt × seed, 정확 VJS·u_mag) 에서 prompt 마다 VJS 최고 = winner, 최저 = loser,
#      평가 prompt 와 겹치는 prompt 는 뺌, margin (ΔVJS ≥ pool 안 같은-prompt 짝 |ΔVJS| 의 B12_MARGIN_Q 분위수), B12_UMAG_FILTER (median: |Δu_mag| ≤ 중앙값).
#      짝 < B12_MIN_TRAIN_PAIRS 이면 ①b extra pool: B12_EXTRA_SRC 에서 평가·B11 prompt 를 뺀 B12_EXTRA_N 개 × B11 과 같은 seed·생성 조건 → 정확 VJS (B11 과 같은 T·stride)
#      → u_mag → 두 pool 로 다시 build. 그래도 짝 < B12_MIN_TRAIN_HARD 이면 판단 불가 (exit 6).
#   ② 짝 latent cache (b12_pairs cache: 생성 때의 마지막 latent + prompt emb) ③ arm 학습: vjs_dpo = b12_train (Flow-DPO, ref = LoRA off),
#      base·videorepa = lora_train.train (B9 와 같은 학습 clip·설정, steps 등은 B12_*) ④ 같은 평가 prompt·seed 로 생성 → VideoPhy SA·PC (+ VideoPhy-2)
#      → 정확 VJS → b5 지표 (u_mag 등) ⑤ b12_table (= b9_table 계산, 판정 arm vjs_dpo − base).
#   B9 재사용 (B12_REUSE): 2026-11-19 workdir 규칙에서 B9 는 arm 마다 method 폴더 (workdir/<mode>/exp_main/<ckpt>/<method>/…) 라
#      옛 B9 <cond> 폴더를 찾던 b12_reuse 는 쓰지 않음 → 모든 arm 을 여기서 돌림 (B12_REUSE=1 이면 알림만).
#   폴더 (workdir 규칙 2026-11-19, 분석 실험 = wd_analysis B12 = workdir/_analysis/physical_aware/B12 = D):
#     D/eval/{B12.json, B12_table.{csv,json,png}, B12_pairs.csv, B12_dpo_pairs{,_b11}.json}, D/record/{cond.txt, pairs/pairs{,_b11}.csv,
#       pool/extra/{prompts.csv, gen/ (list.csv·latent; 영상 없음), vjs/, metrics.jsonl}, stage_times.csv, log/B12.log}, D/results/pool_extra/v<hash>_s<seed>.mp4
#     arm 마다 method 폴더 꼴 A = D/arms/<arm> (shells/others/_paths.sh 의 wd_results·wd_record·wd_eval; 평가 설정 SETTING = <prompt 묶음>_seed<S>[x<n>]_<HxWxT>):
#       A/results/<prompt_name>/v<prompt 글 hash>_s<seed>.mp4 (최종 영상은 여기에만: gen --videos_dir), A/record/<prompt_name>/<N>/{gen/, captions.csv, videophy/, vjs/},
#       A/record/<prompt_name>/generation.txt, A/eval/physical_aware/{videophy,videophy2,pgml_metrics}/<N>/, A/record/train/{train_log.csv, conf.json,
#       train_settings.txt}, A/eval/train/ (loss 곡선). arm 마다 따로인 까닭: gen 은 같은 record/<prompt_name> 아래 다른 gen 의 같은 이름 영상을 공유 영상으로 봄.
#     영상을 읽는 단계 (VideoPhy·VJS·u_mag·표) 는 list.csv·captions.csv 로 (폴더를 훑지 않음).
#   학습 clip latent (base·videorepa): wd_latent_dir <바탕> wan22_<H>x<W>_T=<T> (옛 datasets/physical_aware/aux_latents/… 에 manifest 가 있으면 그것)
#   짝 latent cache (vjs_dpo 학습 입력): wd_data <바탕> pairs B12_c<cond.txt hash> = workdir/<mode>/<exp>/<바탕>/_data/physical_aware/pairs/B12_c<hash>/
#     {manifest.json, <pair_id>.pt} (옛 datasets/physical_aware/aux_latents/b12_pairs/<MODE>_c<hash>/manifest.json 이 있으면 그것)
#   LoRA: ckpt/lora_ckpt/ours/<바탕>/{vjs_dpo,base}/B12/<hp>/seed=S/, VideoREPA ckpt/lora_ckpt/baselines/videorepa/<바탕>/B12/<hp>/seed=S/
#   이어 하기: 단계마다 python 이 끝난 단위 (짝·step·video) 를 건너뜀 → 같은 명령. 설정이 record/cond.txt 와 다르면 멈춤 (exit 2). B12_STOP_AFTER=n = 학습 n step 뒤 멈춤.
#   stage_times.csv: sec = wall, gpu_sec = GPU lock 을 잡은 뒤 걸린 시간 (GPU 단계만).
TODO_LAYOUT=erc
export PYTHONDONTWRITEBYTECODE=1      # python 검사 (DRY_RUN 포함) 가 utils_local/**/__pycache__ 를 쓰지 않게 (Codex r3)
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${B12_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B12_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
TEACH="${B12_REPA_TEACHER_CKPT:-}"
[[ -z "${TEACH}" && "${B12_REPA_TEACHER}" == VideoMAEv2 ]] && TEACH="${ORI_DIR}/ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth"
[[ -z "${TEACH}" ]] && TEACH="${JM}"
read -r -a ARMS <<< "${B12_ARMS//,/ }"
NEED=("${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin")
[[ " ${ARMS[*]} " == *" videorepa "* ]] && NEED+=("${TEACH}")
for f in "${NEED[@]}"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${f}" 3; done
[[ "${B12_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B12_VP2=0 으로 빼기)" 3
BASE_MODEL="$(basename "${WAN}")"
EP="${B12_EVAL_PROMPTS:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}"
CLIPS="${B12_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
DATA="$(wd_latent_dir "${BASE_MODEL}" "wan22_${B12_H}x${B12_W}_T=${B12_T}")" || { echo "[B12] 학습 latent 폴더 이름 실패" >&2; exit 2; }
NCLIP="${B12_CLIPS/#0/all}"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# 평가 설정 이름 (B9 의 _lora_loss_arms_dirs.sh 와 같은 규칙): B12_PROMPT_SET 이 있으면 그것, videophy.txt 전체 = vp<줄 수>, 앞 N = vpfirst<N>, 다른 파일은 B12_PROMPT_SET 필요
b12_prompt_set() {
  if [[ -n "${B12_PROMPT_SET:-}" ]]; then echo "${B12_PROMPT_SET}"; return 0; fi
  local n lim="${B12_EVAL_LIMIT:-0}"
  [[ -f "${EP}" ]] || { echo "[B12] 평가 prompt 파일 없음: ${EP}" >&2; return 2; }
  n="$(grep -v '^[[:space:]]*#' "${EP}" | grep -c '[^[:space:]]')"
  case "$(basename "${EP}")" in
    videophy.txt) if (( lim == 0 || lim >= n )); then echo "vp${n}"; else echo "vpfirst${lim}"; fi;;
    prompts_vp10.txt) if (( lim == 0 || lim >= n )); then echo "vp${n}"; else echo "[B12] prompts_vp10.txt 의 일부 → B12_PROMPT_SET=<이름>" >&2; return 2; fi;;
    *) echo "[B12] 평가 prompt ${EP} 의 묶음 이름을 모름 → B12_PROMPT_SET=<이름>" >&2; return 2;;
  esac
}
PSET="$(b12_prompt_set)" || exit 2
SETTING="$(wd_setting "${PSET}" "${B12_EVAL_SEED0}" "${B12_EVAL_SEEDS}" "${B12_GEN_H}x${B12_GEN_W}x${B12_GEN_T}")" || exit 2
# 설정·선행 불일치: 결과 json (eval/B12.json) 을 '실패' 로 덮어쓰지 않고 멈춤 (die 는 finish 를 부름; Codex r2)
bail() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; exit "${2:-1}"; }
# 선행 B11 (조건부: '예' 만)
B11D="${RES_ROOT}/B11"; B11J="${B11D}/eval/B11.json"; B11C="${B11D}/record/cond.txt"
B11V="없음"
if [[ -f "${B11J}" ]]; then
  B11V="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1])).get('verdict',''))" "${B11J}")"
  if [[ "${B11V}" != 예 && "${FORCE}" != 1 ]]; then
    S="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1])).get('summary','')[:600])" "${B11J}")"
    if [[ "${DRY_RUN}" == 1 ]]; then echo "[B12] DRY_RUN: 선행 B11 판정 '${B11V}' (실제 실행은 exit 5) — 명령 조립만 계속" >&2
    else die "선행 B11 판정이 '${B11V}' (예 아님) → B12 를 돌리지 않음 (FORCE=1 로 무시). B11: ${S}" 5; fi
  fi
elif [[ "${DRY_RUN}" == 1 ]]; then echo "[B12] DRY_RUN: 선행 B11 결과 없음 (${B11J}) — 명령 조립만 계속" >&2
else die "선행 B11 결과 없음: ${B11J} (먼저 bash ${SELF}/vjs_pair_verdict_is_valid.sh)" 3; fi
b11v() { local v=""; [[ -f "${B11C}" ]] && v="$(grep -m1 "^$1=" "${B11C}" | cut -d= -f2-)"; echo "${v:-$2}"; }   # B11 의 생성·VJS 조건 (없으면 run_B11 기본)
P_SEEDS="$(b11v N_SEEDS 4)"; P_SEED0="$(b11v SEED0 0)"; P_H="$(b11v GEN_H 256)"; P_W="$(b11v GEN_W 448)"; P_T="$(b11v GEN_T 17)"; P_NFE="$(b11v NFE 20)"
P_JT="$(b11v JT 8)"; P_JS="$(b11v JSTRIDE 2)"
# B11 pool 의 VJS·latent 는 지금 V-JEPA·Wan 과 같은 model 로 만든 것이어야 (다르면 짝 임계값·학습 latent 가 섞임; Codex r2)
# 짝 방향: B11 이 검증한 VJS 부호와 같아야 (반대 방향으로 winner·loser 를 정하지 않게; Codex r3)
for kv in "vjepa=${JM}" "wan=${WAN}" "VJS_SIGN=${B12_VJS_SIGN}"; do
  k="${kv%%=*}"; want="${kv#*=}"; got="$(b11v "${k}" "")"
  if [[ "${got}" != "${want}" ]]; then
    if [[ "${DRY_RUN}" == 1 ]]; then echo "[B12] DRY_RUN: B11 ${k} '${got:-없음}' ≠ 지금 '${want}' (실제 실행은 exit 2)" >&2
    else bail "B11 pool 의 ${k} (${got:-없음; ${B11C}}) 가 지금 ${k} (${want}) 와 다름 → B11 을 같은 model 로 다시 돌리거나 B12 의 ${k} 를 맞추기" 2; fi
  fi
done
POOL_B11="b11=${B11D}/record/orig/gen,${B11D}/record/orig/vjs,${B11D}/eval/orig/metrics.jsonl"
# 출력을 바꾸는 설정 전부 (batch 크기 중 결과 무관한 것·STOP_AFTER 는 뺌). 다르면 섞지 않고 멈춤.
COND_KEYS="ARMS EVAL_LIMIT EVAL_SEEDS EVAL_SEED0 GEN_H GEN_W GEN_T NFE GEN_BATCH STEPS BATCH RANK LR SEED DPO_BETA VJS_SIGN MARGIN_Q UMAG_FILTER
  MIN_TRAIN_PAIRS MIN_TRAIN_HARD EXTRA_N EXTRA_GEN_BATCH H W T CLIPS REPA_TEACHER REPA_LAYER REPA_DS REPA_COEF REPA_MARGIN JT JSTRIDE VP2 MIN_PAIRS CLIP_MODEL REUSE"
COND_TXT="$(for k in ${COND_KEYS}; do v="B12_${k}"; echo "${k}=${!v}"; done
  echo "eval_prompts=$(fsha "${EP}")"; echo "clips_csv=$(fsha "${CLIPS}")"; echo "extra_src=$(fsha "${B12_EXTRA_SRC}")"; echo "b11_cond=$(fsha "${B11C}")"
  echo "wan=${WAN}"; echo "vjepa=${JM}"; echo "videophy=${VP1}"; echo "videophy2=${VP2}"; echo "teacher=${TEACH}")"
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"
if [[ -f "${RECORD_DIR}/cond.txt" && "$(< "${RECORD_DIR}/cond.txt")" != "${COND_TXT}" ]]; then
  bail "${RECORD_DIR}/cond.txt 가 지금 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "${COND_TXT}") "${RECORD_DIR}/cond.txt" | head -5 | tr '\n' ' ')" 2
fi
JC="T=${B12_JT}_stride=${B12_JSTRIDE}"
CLIP_TAG="$(basename "${B12_CLIP_MODEL}" | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_' | cut -c1-40)_h$(printf '%s' "${B12_CLIP_MODEL}" | sha256sum | cut -c1-8)"
MET_NAME="pgml_${CLIP_TAG}/metrics.jsonl"      # lora_loss_arms_body.sh 와 같은 이름 (재사용 비교용)
PAIRS="${RECORD_DIR}/pairs"; XP="${RECORD_DIR}/pool/extra"
CHASH="$(printf '%s\n' "${COND_TXT}" | sha256sum | cut -c1-8)"
# 짝 latent cache: workdir/<mode>/<exp>/<바탕>/_data/physical_aware/pairs/B12_c<hash> (wd_data). 옛 자리 (datasets/…/b12_pairs/<MODE>_c<hash>) 에
#   manifest 가 이미 있으면 그것 (끝난 cache 를 다시 만들지 않음; wd_latent_dir 와 같은 생각)
CACHE="$(wd_data "${BASE_MODEL}" pairs "B12_c${CHASH}")" || bail "짝 cache 폴더 이름 실패" 2   # 옛 datasets 자리는 쓰지 않음 (manifest 를 덮어쓸 수 있어서)
loss_of() { case "$1" in baseline) echo "";; videorepa) echo repa;; *) echo "$1";; esac; }
HP_COMMON="r${B12_RANK}_lr${B12_LR}_bs${B12_BATCH}_steps${B12_STEPS}"
train_txt() {   # 그 arm 의 학습 설정·입력 전부 (hp 의 _t hash)
  local l; l="$(loss_of "$1")"
  printf '%s\n' "loss=${l}" "steps=${B12_STEPS}" "batch=${B12_BATCH}" "rank=${B12_RANK}" "lr=${B12_LR}" "seed=${B12_SEED}" "wan=${WAN}"
  case "${l}" in
    vjs_dpo) printf '%s\n' "beta=${B12_DPO_BETA}" "pairs=$(fsha "${CACHE}/manifest.json")" "ref=lora_off";;
    base|repa) printf '%s\n' "H=${B12_H}" "W=${B12_W}" "T=${B12_T}" "clips=${B12_CLIPS}" "clips_csv=$(fsha "${CLIPS}")" "data=${DATA}";;&
    repa) printf '%s\n' "teacher=${B12_REPA_TEACHER}" "teacher_ckpt=${TEACH}" "layer=${B12_REPA_LAYER}" "ds=${B12_REPA_DS}" "coef=${B12_REPA_COEF}" \
            "margin=${B12_REPA_MARGIN}";;
  esac
}
hp_of() {
  local h; h="$(train_txt "$1" | sha256sum | cut -c1-8)"
  case "$(loss_of "$1")" in
    vjs_dpo) echo "${HP_COMMON}_beta${B12_DPO_BETA}_mq${B12_MARGIN_Q}_u${B12_UMAG_FILTER}_t${h}";;
    repa) echo "${HP_COMMON}_clips${NCLIP}_${B12_REPA_TEACHER}_L${B12_REPA_LAYER}_ds${B12_REPA_DS}_c${B12_REPA_COEF}_m${B12_REPA_MARGIN}_t${h}";;
    *) echo "${HP_COMMON}_clips${NCLIP}_t${h}";;
  esac
}
# lora_train.train 인자 (--out·--stop_after 빼고)
train_args() {
  local l; l="$(loss_of "$1")"
  TA=(--loss "${l}" --ckpt "${WAN}" --data "${DATA}" --steps "${B12_STEPS}" --batch_size "${B12_BATCH}" --lr "${B12_LR}" --rank "${B12_RANK}" --seed "${B12_SEED}")
  [[ "${l}" == repa ]] && TA+=(--repa_teacher "${B12_REPA_TEACHER}" --repa_teacher_ckpt "${TEACH}" --repa_layer "${B12_REPA_LAYER}" --repa_ds "${B12_REPA_DS}"
        --repa_margin "${B12_REPA_MARGIN}" --lambda_mode fixed --lambda0 "${B12_REPA_COEF}" --clip_root "${ROOT}" --vjepa "${JM}")
  return 0
}
lora_dir() {
  local l; l="$(loss_of "$1")"
  if [[ "${l}" == repa ]]; then echo "${ORI_DIR}/ckpt/lora_ckpt/baselines/videorepa/${BASE_MODEL}/B12/$(hp_of "$1")/seed=${B12_SEED}"
  else echo "${ORI_DIR}/ckpt/lora_ckpt/ours/${BASE_MODEL}/${l}/B12/$(hp_of "$1")/seed=${B12_SEED}"; fi
}
# arm_dirs <arm>: arm 의 method 폴더 꼴 자리 (shells/others/_paths.sh) → AM A_RES A_REC A_VP A_VP2 A_MET A_TR A_TE
arm_dirs() {
  [[ "$1" =~ ^[A-Za-z0-9_]+$ ]] || bail "arm 이름 '$1'" 2
  AM="${RES_DIR}/arms/$1"
  A_RES="$(wd_results "${AM}" "${SETTING}")" && A_REC="$(wd_record "${AM}" "${SETTING}")" && A_VP="$(wd_eval "${AM}" videophy "${SETTING}")" \
    && A_VP2="$(wd_eval "${AM}" videophy2 "${SETTING}")" && A_MET="$(wd_eval "${AM}" pgml_metrics "${SETTING}")" && A_TR="$(wd_train_record "${AM}")" \
    && A_TE="$(wd_train_eval "${AM}")" || bail "$1 폴더 이름 실패 (setting ${SETTING})" 2
}
echo "[B12] (${MODE}) arms=${ARMS[*]} | B11 판정 ${B11V} | pool B11 ${P_H}×${P_W}×${P_T} nfe ${P_NFE} seed ${P_SEED0}+${P_SEEDS} VJS T=${P_JT} s=${P_JS} \
| 짝 margin_q ${B12_MARGIN_Q} u_mag ${B12_UMAG_FILTER} min ${B12_MIN_TRAIN_PAIRS} (extra ${B12_EXTRA_N}, hard ${B12_MIN_TRAIN_HARD}) \
| 학습 steps ${B12_STEPS} batch ${B12_BATCH} rank ${B12_RANK} lr ${B12_LR} β ${B12_DPO_BETA} seed ${B12_SEED} | eval ${B12_EVAL_LIMIT}×${B12_EVAL_SEEDS} \
(seed0 ${B12_EVAL_SEED0}) ${B12_GEN_H}×${B12_GEN_W}×${B12_GEN_T} nfe ${B12_NFE} | VJS ${JC} | VideoPhy-2 ${B12_VP2} | CLIP ${B12_CLIP_MODEL} | setting ${SETTING}" | tee -a "${LOG}"
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" "${PY}")
ST="${RECORD_DIR}/stage_times.csv"; TS="${RECORD_DIR}/.gpu_t0"
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
  printf '%s\n' "${COND_TXT}" > "${RECORD_DIR}/cond.txt.tmp" && mv "${RECORD_DIR}/cond.txt.tmp" "${RECORD_DIR}/cond.txt"
fi
# stage <이름> <gpu 0|1> <명령…> (vjs_pair_verdict_body.sh 와 같음): gpu 1 이면 GPU_LOCK 을 잡은 뒤 실행, lock 을 잡은 뒤 시간 = gpu_sec. rc 75 (GPU 양보) 는 '중단'.
stage() {
  local name="$1" g="$2"; shift 2; local t0 rc gs=""; t0=$(date +%s)
  if [[ "${g}" == 1 && "${DRY_RUN}" != 1 ]]; then
    rm -f "${TS}"
    if [[ -n "${GPU_LOCK:-}" ]]; then run flock "${GPU_LOCK}" bash -c 'date +%s > "$0"; exec "$@"' "${TS}" "$@"
    else run bash -c 'date +%s > "$0"; exec "$@"' "${TS}" "$@"; fi
    rc=$?; [[ -s "${TS}" ]] && gs=$(( $(date +%s) - $(< "${TS}") ))
  else run "$@"; rc=$?; fi
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,gpu_sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${gs},${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  return ${rc}
}
jget() { [[ -f "$1" ]] && "${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))[sys.argv[2]])" "$1" "$2"; }
BUILD=(-m utils_local.physical_aware.b12_pairs build --eval_prompts "${EP}" --eval_limit "${B12_EVAL_LIMIT:-0}" --vjs_sign "${B12_VJS_SIGN}"
       --margin_q "${B12_MARGIN_Q}" --umag_filter "${B12_UMAG_FILTER}" --min_pairs "${B12_MIN_TRAIN_PAIRS}" --wan_ckpt "${WAN}" --vjepa "${JM}")
# 2. [Run]
# ① 선호 짝 (B11 pool)
stage pairs_b11 0 "${PYC[@]}" "${BUILD[@]}" --pool "${POOL_B11}" --out_csv "${PAIRS}/pairs_b11.csv" --out_json "${EVAL_DIR}/B12_dpo_pairs_b11.json" \
    || die "B11 pool 짝 만들기 실패"
POOLS=(--pool "${POOL_B11}")
NEED_MORE="$(jget "${EVAL_DIR}/B12_dpo_pairs_b11.json" need_more)"; [[ "${DRY_RUN}" == 1 ]] && NEED_MORE=True   # DRY_RUN 은 extra 명령까지 보임
if [[ "${NEED_MORE}" == True && "${B12_EXTRA_N}" -gt 0 ]]; then
  # ①b extra pool: B11 과 같은 생성·VJS 조건, 평가·B11 prompt 와 겹치지 않는 prompt
  stage extra_prompts 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs extra --src "${B12_EXTRA_SRC}" --n "${B12_EXTRA_N}" --exclude "${EP}" \
      --eval_limit "${B12_EVAL_LIMIT:-0}" --exclude_csv "${B11D}/record/prompts.csv" --out "${XP}/prompts.csv" || die "extra prompt 고르기 실패"
  # 영상은 D/results/pool_extra 에 바로 (gen --videos_dir), list.csv·latent 는 record/pool/extra/gen (VJS·u_mag·짝은 list.csv 로 읽음)
  stage extra_gen 1 "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${XP}/prompts.csv" --out "${XP}/gen" \
      --videos_dir "${RESULTS_DIR}/pool_extra" --n_seeds "${P_SEEDS}" \
      --seed0 "${P_SEED0}" --H "${P_H}" --W "${P_W}" --T "${P_T}" --nfe "${P_NFE}" --batch_size "${B12_EXTRA_GEN_BATCH}" --cpu_offload "${CPU_OFFLOAD:-1}" \
      || die "extra pool 생성 실패 (같은 명령으로 이어서)"
  stage extra_vjs 1 "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${P_JT}" --stride "${P_JS}" --window center \
      --batch_size "${B12_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${XP}/gen" --list "${XP}/gen/list.csv" --out "${XP}/vjs" \
      || die "extra pool 정확 VJS 실패 (같은 명령으로 이어서)"
  stage extra_umag 1 "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${XP}/gen" --out "${XP}/metrics.jsonl" --max_frames "${P_T}" \
      --clip_model "" --batch_size "${B12_MET_BATCH}" || die "extra pool u_mag 실패"
  POOLS+=(--pool "extra=${XP}/gen,${XP}/vjs,${XP}/metrics.jsonl")
fi
stage pairs 0 "${PYC[@]}" "${BUILD[@]}" "${POOLS[@]}" --out_csv "${PAIRS}/pairs.csv" --out_json "${EVAL_DIR}/B12_dpo_pairs.json" || die "짝 만들기 실패"
NP="$(jget "${EVAL_DIR}/B12_dpo_pairs.json" n_pairs)"
if [[ "${DRY_RUN}" != 1 ]] && (( NP < B12_MIN_TRAIN_HARD )); then
  finish "판단 불가" "$(cat "${EVAL_DIR}/B12_dpo_pairs.json")" "학습 짝 ${NP} < ${B12_MIN_TRAIN_HARD} (B12_MIN_TRAIN_HARD): VJS-DPO 를 학습할 짝이 모자람" \
      "${EVAL_DIR}/B12_dpo_pairs.json" "${PAIRS}/pairs.csv"; exit 6
fi
# ② 짝 latent cache
stage cache 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs cache --pairs "${PAIRS}/pairs.csv" --out "${CACHE}" || die "짝 cache 실패"
# ③ arm 학습 (B9 재사용은 새 workdir 규칙에서 쓰지 않음: 머리말)
[[ "${B12_REUSE}" == 1 ]] && echo "[B12] B12_REUSE=1: 새 workdir 규칙 (B9 = arm 마다 method 폴더) 에서는 B9 결과를 찾지 않음 → 모든 arm 을 여기서 돌림" | tee -a "${LOG}"
NEED_AUX=0
for arm in "${ARMS[@]}"; do [[ "${arm}" == base || "${arm}" == videorepa ]] && NEED_AUX=1; done
if [[ "${NEED_AUX}" == 1 ]]; then
  stage aux_data 1 "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
      --limit "${B12_CLIPS}" --H "${B12_H}" --W "${B12_W}" --T "${B12_T}" || die "학습 clip latent 실패"
fi
for arm in "${ARMS[@]}"; do
  l="$(loss_of "${arm}")"; [[ -z "${l}" ]] && continue
  LD="$(lora_dir "${arm}")"; arm_dirs "${arm}"
  case "${l}" in
    vjs_dpo) stage "train_${arm}" 1 "${PYE[@]}" -m utils_local.physical_aware.b12_train --ckpt "${WAN}" --data "${CACHE}" --out "${LD}" --steps "${B12_STEPS}" \
               --batch_size "${B12_BATCH}" --lr "${B12_LR}" --rank "${B12_RANK}" --seed "${B12_SEED}" --dpo_beta "${B12_DPO_BETA}" --stop_after "${B12_STOP_AFTER:-0}" \
               || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)";;
    *) train_args "${arm}"
       stage "train_${arm}" 1 "${PYE[@]}" -m utils_local.lora_train.train "${TA[@]}" --out "${LD}" --stop_after "${B12_STOP_AFTER:-0}" \
           || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)";;
  esac
  if [[ "${DRY_RUN}" != 1 && ! -f "${LD}/lora.safetensors" ]]; then
    finish "중단" null "${arm} 학습이 step $(tail -1 "${LD}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B12_STOP_AFTER; 같은 명령으로 이어서)" "${LD}"
    exit 130
  fi
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.plot_loss --log "${LD}" --id "${TODO_ID}" --name "${TODO_NAME}" --arm "${arm}" \
      --copy_to "${A_TE}" || echo "[B12] ${arm} loss 곡선 건너뜀"
  run mkdir -p "${A_TR}"; run cp -p "${LD}/train_log.csv" "${LD}/conf.json" "${A_TR}/"
  [[ "${DRY_RUN}" == 1 ]] || { { train_txt "${arm}"; echo "lora_dir=${LD}"; } > "${A_TR}/train_settings.txt.tmp" && mv "${A_TR}/train_settings.txt.tmp" "${A_TR}/train_settings.txt"; }
done
# ④ 평가: 생성 (영상은 arm 의 results/<prompt_name>/ 에 바로) → VideoPhy (+2) → 정확 VJS → b5 지표. 모두 list.csv·captions.csv 로 읽음.
EV=(--prompts "${EP}" --limit_prompts "${B12_EVAL_LIMIT:-0}" --n_seeds "${B12_EVAL_SEEDS}" --seed0 "${B12_EVAL_SEED0}")
caps() {
  run "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));t=sys.argv[2]+'.tmp';w=csv.writer(open(t,'w',newline=''));w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];del w;os.replace(t,sys.argv[2])" "$1" "$2"
}
for arm in "${ARMS[@]}"; do
  l="$(loss_of "${arm}")"; arm_dirs "${arm}"; G="${A_REC}/gen"
  wd_guard_generation "${AM}" "${SETTING}" || bail "${arm}: 같은 results 폴더에 다른 생성 조건의 영상이 있음 (섞지 않음)" 2
  stage "gen_${arm}" 1 "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" "${EV[@]}" --out "${G}" --videos_dir "${A_RES}" --H "${B12_GEN_H}" --W "${B12_GEN_W}" \
      --T "${B12_GEN_T}" --nfe "${B12_NFE}" --batch_size "${B12_GEN_BATCH}" --rank "${B12_RANK}" --cpu_offload "${CPU_OFFLOAD:-1}" \
      ${l:+--lora "$(lora_dir "${arm}")/lora.safetensors"} || die "${arm} 평가 생성 실패"
  run mkdir -p "${A_REC}"; caps "${G}/list.csv" "${A_REC}/captions.csv" || die "${arm} caption 목록 실패"
done
for arm in "${ARMS[@]}"; do
  arm_dirs "${arm}"; G="${A_REC}/gen"
  stage "videophy_${arm}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${A_RES}" \
      --captions "${A_REC}/captions.csv" --ckpt "${VP1}" --eval_dir "${A_VP}" --record_dir "${A_REC}/videophy" \
      --batch_size "${B12_VP_BATCH}" || die "${arm} VideoPhy 실패"
  if [[ "${B12_VP2}" == 1 ]]; then
    stage "videophy2_${arm}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${A_RES}" \
        --captions "${A_REC}/captions.csv" --ckpt "${VP2}" --eval_dir "${A_VP2}" --record_dir "${A_REC}/videophy" \
        --batch_size "${B12_VP_BATCH}" || die "${arm} VideoPhy-2 실패"
  fi
  stage "vjs_${arm}" 1 "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B12_JT}" --stride "${B12_JSTRIDE}" --window center \
      --batch_size "${B12_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${G}" --list "${G}/list.csv" --out "${A_REC}/vjs" \
      || die "${arm} 정확 VJS 실패 (같은 명령으로 이어서)"
  stage "metrics_${arm}" 1 "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${G}" --out "${A_MET}/${MET_NAME}" \
      --max_frames "${B12_GEN_T}" --clip_model "${B12_CLIP_MODEL}" --batch_size "${B12_MET_BATCH}" || die "${arm} b5 지표 실패"
done
# ⑤ 표·판정 (b9_table 의 --arm_dir 꼴: arm 마다 method 폴더 + setting)
ARM_DIRS=(); for arm in "${ARMS[@]}"; do arm_dirs "${arm}"; ARM_DIRS+=(--arm_dir "${arm}=${AM}"); done
stage table 0 "${PYC[@]}" -m utils_local.physical_aware.b12_table --cond_dir "${RES_DIR}" "${ARM_DIRS[@]}" --setting "${SETTING}" --verdict_ref base --verdict_arms vjs_dpo --arms "$(IFS=,; echo "${ARMS[*]}")" \
    --metrics_name "${MET_NAME}" --jepa_sign "${B12_VJS_SIGN}" --min_pairs "${B12_MIN_PAIRS}" || die "arm 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${EVAL_DIR}/B12_table.json"
GH="$(awk -F, 'NR>1 && $3!="" {s+=$3} END {printf "%.2f", s/3600}' "${ST}")"
IFS=$'\t' read -r v msg <<< "$("${PY}" - "${J}" "${EVAL_DIR}/B12_dpo_pairs.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); d = r["verdict"]; p = json.load(open(sys.argv[2]))
f = lambda x: "n/a" if x is None else f"{x:.3g}"
arms = "; ".join(f"{a}: SA raw {f(s['videophy_SA_raw_mean'])} PC raw {f(s['videophy_PC_raw_mean'])} (≥0.5 {f(s['videophy_PC'])}) "
                 f"VP2 PC {f(s['videophy2_PC_mean'])} VJS {f(s['vjs_mean'])} u_mag {f(s['u_mag_mean'])}" for a, s in r["arms"].items())
print(d["verdict"], f"vjs_dpo − base (공통 짝 {d.get('n_joint')}): PC 원점수 차 {f(d.get('pc_mean_diff'))} (부호 p {f(d.get('pc_sign_p'))}, "
      f"u_mag 보정 {f(d.get('pc_adj_effect'))}), SA 차 {f(d.get('sa_mean_diff'))} — {d['reason']} | 학습 짝 {p['n_pairs']} (prompt {p['n_prompts']}) | {arms}", sep="\t")
PY
)"
EXTRA_JSON="\"gpu_hours_stage\": ${GH}, \"b11_verdict\": \"${B11V}\", \"n_train_pairs\": ${NP}"
finish "${v}" "$(cat "${J}")" "${msg}" "${J}" "${EVAL_DIR}/B12_table.csv" "${EVAL_DIR}/B12_table.png" "${EVAL_DIR}/B12_pairs.csv" "${EVAL_DIR}/B12_dpo_pairs.json" "${ST}"
