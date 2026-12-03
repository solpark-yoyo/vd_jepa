#!/bin/bash
# VJS positive·negative InfoNCE LoRA loss (B18)
# B18 (online): 학습 DB 의 VJS 로 나눈 positive·negative 로 batch 안 InfoNCE LoRA loss — ours (vjs_infonce), ours (vjs_infonce_temporal)
# =====================================================================================================
# Exp: B18 online. 학습 DB = B9 와 같은 OpenVid clip 8 개 (examples/assets/physical_aware/b3c_train_clips.csv 앞 8, 공용 latent
#      B18 자기 것 workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/latents/wan22_256x448_T=17_<arm method> (aux_data 로 만듦; auto 규모의 공용 캐시는 읽기만);
#      학습 시작 때 GPU lock 안에서 manifest stem = csv 앞 8 확인).
#      split (B9 rw 의 학습 clip 정확 Full VJS 를 다시 씀: window start, T 8 stride 2; 측정 조건 condition.json 확인):
#        vjs      = Full VJS 의 아래 q (ceil(q·8) clip) = negative, 나머지 = positive          → <arm 폴더>/record/split/split_vjs.csv
#        temporal = VJS − VJS(frame shuffle, B9 rw_vjs_shuffle) 의 아래 q = negative          → <arm 폴더>/record/split/split_temporal.csv
#      arm (B9 Wan arm 과 같은 256×448×17·40 step·rank 16·lr 1e-4·seed 0): vjs_infonce (split vjs) · vjs_infonce_temporal (split temporal)
#        (physical_aware/b18_train.py + losses/vjs_infonce.py): step 마다 B clip (negative n + positive), positive anchor 마다
#        L_FM + λ·InfoNCE(z = V-JEPA 2 평균 token (L2) of Dec(x̂0), x̂0 = x_t − σv; positive = 자기 clean feature (K), negative = batch negative
#        clean feature, τ), anchor 평균, λ gradnorm × λ0; decode VJP = aprx_vjs 경로. negative 는 FM 대상 아님.
#      base·VideoREPA 등은 다시 학습하지 않고 이미 있는 같은 평가 설정의 method 폴더 행을 표에 넣음 (B2c_vp10: baseline·base·videorepa·aprx_vjs·vjs_rw·
#        vjs_rw_temporal, B14: PGML·PGML-trans·lpmc_trans (B14 표의 설정 lr 5e-5 λ0 0.01)); 생성 설정·video·caption·평가기가 같은지 먼저 확인.
#      평가 = B2c_vp10 와 같은 Wan 생성 (jepa_reward.gen 256×448×17 NFE 20, prompt 10 = B2c 표 폴더 record/prompts_vp10.txt,
#      seed 42, prompt 당 1 영상) → physbench.videophy_eval (videophy·videophy2) → 표 (0–1, VideoREPA 4 열 + 범주별 SA·PC).
#      학습 loss: 고정 probe (b17_probe, B17 와 같은 설정: 학습 clip 8 × σ 8 × noise 2, noise base 17000) before (LoRA 없음) → 새 LoRA,
#      split 의 positive·negative clip 으로도 나눔.
# 목적: VJS 하위 clip 을 negative 로 쓰는 InfoNCE 항이 같은 data 의 base·VideoREPA 보다 VideoPhy 물리 점수를 올리는지 (owner 2026-11-18)
# 판정 기준: 표만 (10 prompt 라 참고): ours (vjs_infonce·vjs_infonce_temporal) 중 하나라도 VideoPhy SA·PC 가 VideoREPA 보다 둘 다 높으면 "예".
#            probe: 각 arm 의 자기 split 에서 Δ_pos − Δ_neg 를 같이 적음
# 선행: B9 (clips8 steps40) rw 측정 (_data/physical_aware/rw/<B18_RW_NAME>/{list.csv, vjs, vjs_shuffle}), B2c_vp10·B14 평가 method 폴더, 공용 latent 8 clip.
#       ckpt: original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, vjepa2-vitl-fpc64-256, evaluator/phyeval/{videocon_physics,videophy_2_auto}
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh       Detach: DETACH=1 …       Dry-run: DRY_RUN=1 …   (끊기면 같은 명령으로 이어서)
# 결과 (workdir 규칙 2026-11-18, 폴더 조립 = shells/others/_paths.sh):
#   arm 마다 MDIR = workdir/<ckpt>/<arm>/res=…/clips=…/steps=…/lr=…/rank=…/[lam_mode=…/]lam=…/neg=…/batch=…/nneg=…/K=…/tau=…/seed=S/
#     results/<setting>/*.mp4, eval/physical_aware/{videophy,videophy2}/<setting>/, eval/train/loss_curve_<arm>.*,
#     record/<setting>/{gen/, captions.csv, videophy/, gen_cond.txt}, record/train/{train_log.csv, loss_curve.*, train_settings.txt (lora_dir= 포함)},
#     record/split/{split_vjs|split_temporal}.{csv,json}
#   표    workdir/<ckpt>/_tables/physical_aware/videophy/<setting>/B18/<TAG>/{B18_table.*, B18_probe.*, B18_probe_split_*}
#   probe workdir/<ckpt>/_tables/physical_aware/b17_probe/<setting>/B18/<TAG>/record/{models.csv, rows/}
#   실행  workdir/<ckpt>/_runs/physical_aware/B18/{eval/B18.json, record/log/B18.log, record/B18_stage_times.csv}
#   LoRA: ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{vjs_infonce,vjs_infonce_temporal}/B18/<hp>/seed=S/ (자리 그대로; 옛 자리의 rw 경로로 hash 가
#         바뀐 경우 record/train/train_settings.txt 의 lora_dir 를 다시 씀 — wd_lora_reuse)
# Env:     4090 공용, conda env vd. GPU: 시작 전에 한 번 gpu_yield (shells/others/check/gpu_yield.sh; B18_GPU_WAIT=0 이면 안 함), 그 뒤 GPU 단계마다
#          flock ${GPU_LOCK} (기본 ~/tmp/gpu4090.lock). 다른 process 는 건드리지 않음. batch: B18_BATCH_CLIPS·B18_GEN_BATCH·B18_VP_BATCH·B18_PROBE_BATCH
# =====================================================================================================
set -o pipefail
SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh"
source "${ROOT}/shells/others/_paths.sh"
cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TOPIC=physical_aware; MODE="${B18_MODE:-online}"; DRY_RUN="${DRY_RUN:-0}"
export PYTHONNOUSERSITE=1
[[ -w "${TMPDIR:-/tmp}" ]] || export TMPDIR="${HOME}/tmp"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TMPDIR}" 2> /dev/null
PY="${B_PYTHON:-$(pick_python)}"
# 1. [Parser] — 값 (모두 환경변수로 덮어씀) 과 폴더 조립 (shells/others/_paths.sh 함수로만)
H="${B18_H:-256}"; W="${B18_W:-448}"; T="${B18_T:-17}"
GH="${B18_GEN_H:-${H}}"; GW="${B18_GEN_W:-${W}}"; GT="${B18_GEN_T:-${T}}"   # 평가 생성 크기 (기본 = 학습 크기)
BB_ARG=(); [[ "${WAN_BACKBONE:-wan}" == wan ]] || BB_ARG=(--backbone "${WAN_BACKBONE}")   # 바탕 모델 backend (기본 wan = Wan2.2, 인자 없음)
NCLIP="${B18_CLIPS:-8}"; STEPS="${B18_STEPS:-40}"; RANK="${B18_RANK:-16}"; LR="${B18_LR:-1e-4}"; SEED="${B18_SEED:-0}"
NEG_Q="${B18_NEG_Q:-0.1}"; TAU="${B18_TAU:-0.1}"; CLMODE="${B18_LAMBDA_MODE:-gradnorm}"; CL0="${B18_LAMBDA0:-0.1}"; OFFLOAD="${B18_OFFLOAD:-1}"
BCLIPS="${B18_BATCH_CLIPS:-4}"; NNEGB="${B18_N_NEG_BATCH:-1}"; NPOS="${B18_N_POS:-1}"   # step 당 B clip (그중 negative 수), anchor 당 positive 수 K
CJT="${B18_CON_JT:-8}"; CJS="${B18_CON_JSTRIDE:-2}"                                     # InfoNCE feature 의 frame 창 (aprx_vjs 와 같은 가운데 창)
JT="${B18_RW_JT:-8}"; JSTRIDE="${B18_RW_JS:-2}"                                                                         # split 점수 = B9 rw 측정 (window start, T 8 stride 2; condition.json 으로 확인)
EVAL_SEED="${B18_EVAL_SEED:-42}"; NFE="${B18_NFE:-20}"; GEN_BATCH="${B18_GEN_BATCH:-2}"; VP_BATCH="${B18_VP_BATCH:-4}"
PROBE_SIG="${B18_PROBE_SIGMAS:-8}"; PROBE_NOISE="${B18_PROBE_NOISE:-2}"; PROBE_BASE="${B18_PROBE_NOISE_BASE:-17000}"; PROBE_BATCH="${B18_PROBE_BATCH:-8}"
ARMS_S="${B18_ARMS:-vjs_infonce,vjs_infonce_temporal}"   # 학습 arm = b18_train 의 loss 이름 (이 순서로 GPU)
set -f; ARMS=(${ARMS_S//,/ }); set +f
(( ${#ARMS[@]} > 0 )) || { echo "[${TODO_ID}] B18_ARMS 가 비었음" >&2; exit 2; }
for arm in "${ARMS[@]}"; do
  case "${arm}" in vjs_infonce|vjs_infonce_temporal) ;; *) echo "[${TODO_ID}] 모르는 arm: ${arm}" >&2; exit 2;; esac
done
GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"; GPU_WAIT="${B18_GPU_WAIT:-1}"; IDLE_MIN_B18="${B18_IDLE_MIN:-30}"; IDLE_INTERVAL="${B18_IDLE_INTERVAL:-60}"
CKO="${ROOT}/ckpt/original_ckpt"
WAN="${B18_WAN:-${CKO}/ours/Wan2.2-TI2V-5B-Diffusers}"; BASE_NAME="$(basename "${WAN}")"; CKPT="${BASE_NAME}"
JM="${MODEL_KEY:-${CKO}/vjepa2-vitl-fpc64-256}"
VP1="${CKO}/evaluator/phyeval/videocon_physics"; VP2C="${CKO}/evaluator/phyeval/videophy_2_auto"
CLIPS_CSV="${B18_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
NCLIP_N="${NCLIP}"; [[ "${NCLIP}" == all ]] && NCLIP_N="$("${PY}" -c "import csv,sys;print(len(list(csv.DictReader(open(sys.argv[1])))))" "${CLIPS_CSV}")"   # 폴더 이름은 all, 인자는 실제 clip 수
RES="${H}x${W}x${T}"
PSET="${B18_PROMPT_SET:-vp10}"                                                          # 평가 prompt 묶음 (vp10 외는 B18_EVAL_PROMPTS 도 줘야 함)
[[ "${PSET}" == vp10 || -n "${B18_EVAL_PROMPTS:-}" ]] || { echo "[${TODO_ID}] B18_PROMPT_SET=${PSET} 이면 B18_EVAL_PROMPTS=<prompt 파일> 도" >&2; exit 2; }
SETTING="$(wd_setting "${PSET}" "${EVAL_SEED}" 1 "${GH}x${GW}x${GT}")" || exit 2
B2C_TD="$(wd_table "${CKPT}" videophy "${SETTING}" B2c)" || exit 2
EP="${B18_EVAL_PROMPTS:-${B2C_TD}/record/prompts_vp10.txt}"; [[ -n "${B18_EVAL_PROMPTS:-}" || -f "${EP}" ]] || EP="${ROOT}/examples/assets/physical_aware/prompts_vp10.txt"   # B2c 표가 없으면 같은 10 개 prompt 원본
REF_CSV="${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/reference.csv"
# 학습 latent (2026-11-19 owner: method 마다 따로, B9 것을 읽지 않음) = wd_latent_dir <ckpt> <prefix>_<H>x<W>_T=<T>_<arm method 이름 + 로 이음>
#   → workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/latents/<이름>; 여기서 aux_data 로 만듦 (끝난 clip 은 건너뜀). B18_DATA 로 바꿀 수 있음.
#   B18_DATA = TRAIN_DATA_SHARED (_train_scale.sh scale_prepare 의 공용 캐시) 이면 읽기만: aux_data 를 돌리지 않음 (DATA_RO=1).
DATA="${B18_DATA:-$(wd_latent_dir "${CKPT}" "${WAN_DATA_PREFIX:-wan22}_${H}x${W}_T=${T}_$(printf '%s\n' "${ARMS[@]}" | sort -u | paste -sd+)")}" || exit 2
DATA_RO=0; [[ -n "${TRAIN_DATA_SHARED:-}" && "${DATA}" == "${TRAIN_DATA_SHARED}" ]] && DATA_RO=1
RW_NAME="${B18_RW_NAME:-res=${H}x${W}x${T}_clips=${NCLIP}_jT=${JT}_js=${JSTRIDE}$(if [[ -f "${TRAIN_LIST_CSV:-}" ]]; then printf '_list=%s' "$(sha256sum "${TRAIN_LIST_CSV}" | cut -c1-8)"; fi)}"                              # 학습 clip 정확 VJS (B9 clips8 의 rw 측정) 캐시 이름
RW_SRC="${B18_RW_SRC:-$(dirname "$(wd_data "${CKPT}" rw x)")/${RW_NAME}}"
# 다시 쓰는 행 (표시 이름=<method 폴더>@<평가 설정>; b18_report 가 eval/physical_aware/{videophy,videophy2}/<설정>·record/<설정> 을 찾음)
B9K=(res="${RES}" clips=8 steps=40 lr=1e-4 rank=16 batch=1)
B14K=(res="${RES}" clips=8 steps=40 lr=5e-5 rank=16 lam=0.01 batch=1 seed=0)
ext_row() { local d; d="$(wd_method_dir "${CKPT}" "${@:2}")" || return 2; printf '%s=%s@%s' "$1" "${d}" "${SETTING}"; }
EXT_ROWS=(
  "$(ext_row baseline baseline)"
  "$(ext_row base base "${B9K[@]}" seed=0)"
  "$(ext_row VideoREPA videorepa "${B9K[@]}" teacher=VideoMAEv2 layer=13 ds=1 coef=0.5 margin=0.1 seed=0)"
  "$(ext_row PGML pgml "${B14K[@]}")"
  "$(ext_row PGML-trans pgml_trans "${B14K[@]}")"
  "$(ext_row "ours (aprx_vjs)" aprx_vjs "${B9K[@]}" lam=0.1 topk=3 jT=8 js=2 seed=0)"
  "$(ext_row "ours (vjs_rw)" vjs_rw "${B9K[@]}" beta=1.0 sign=1 group=all jT=8 js=2 seed=0)"
  "$(ext_row "ours (vjs_rw_temporal)" vjs_rw_temporal "${B9K[@]}" beta=1.0 sign=1 group=all jT=8 js=2 seed=0)"
  "$(ext_row "ours (lpmc_trans)" lpmc_trans "${B14K[@]}")"
)
for x in "${EXT_ROWS[@]}"; do [[ "${x}" == *@* ]] || { echo "[${TODO_ID}] 다시 쓰는 행 폴더 조립 실패" >&2; exit 2; }; done
EXT_DEFAULT="$(IFS=';'; echo "${EXT_ROWS[*]}")"
EXT_S="${B18_EXT:-${EXT_DEFAULT}}"
RUN_DIR="$(wd_run "${CKPT}" "${B18_RUN_ID:-${TODO_ID}}")" || exit 2   # B18_RUN_ID = front-end (run_<method>_wan.sh) 의 실행 단위 이름
LOG="${RUN_DIR}/record/log/${TODO_ID}.log"; RES_JSON="${RUN_DIR}/eval/${TODO_ID}.json"; ST="${RUN_DIR}/record/${TODO_ID}_stage_times.csv"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
mdir_of() {   # arm → method 폴더 (한 hp 에 한 폴더 k=v; 순서는 _paths.sh). InfoNCE feature 창은 기본 (T 8 stride 2) 과 다를 때만 jT·js 폴더
  local win=(); [[ "${CJT}" == 8 && "${CJS}" == 2 ]] || win=(jT="${CJT}" js="${CJS}")
  wd_method_dir "${CKPT}" "$1" res="${RES}" clips="${NCLIP}" steps="${STEPS}" lr="${LR}" rank="${RANK}" lam_mode="${CLMODE}" lam="${CL0}" \
    neg="${NEG_Q}" batch="${BCLIPS}" nneg="${NNEGB}" K="${NPOS}" tau="${TAU}" "${win[@]}" seed="${SEED}"
}
split_kind() { case "$1" in vjs_infonce_temporal) echo temporal;; *) echo vjs;; esac; }
declare -A MD
for arm in "${ARMS[@]}"; do MD[${arm}]="$(mdir_of "${arm}")" || { echo "[${TODO_ID}] ${arm} 폴더 조립 실패" >&2; exit 2; }; done
split_of() { echo "${MD[$1]}/record/split/split_$(split_kind "$1").csv"; }
split_new() { echo "${MD[$1]}/record/split/.new/split_$(split_kind "$1").csv"; }   # 새로 계산한 split 은 여기에 먼저 (확인 뒤에만 본 자리로)
split_commit() {   # 있던 split 과 내용이 다르면 그대로 두고 멈춤 (기록을 덮어쓰지 않음), 같거나 없으면 csv·json 을 본 자리로 rename
  local new old; new="$(split_new "$1")"; old="$(split_of "$1")"
  if [[ -f "${old}" ]] && ! cmp -s "${new}" "${old}"; then
    die "${old} 가 지금 rw 점수로 계산한 split 과 다름 (sha $(fsha "${old}") ≠ $(fsha "${new}"); 있던 기록은 그대로 둠, 새 계산은 ${new})" 2
  fi
  mv -f "${new%.csv}.json" "${old%.csv}.json" && mv -f "${new}" "${old}" || die "$1 split 저장 실패"
}
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  mkdir -p "$(dirname "${LOG}")"
  DETACH=0 setsid nohup bash "${SELF}" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID}_online $(date -u +%FT%TZ) ${LOG}" >> "${ROOT}/workdir/run.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (log ${LOG})"; exit 0
fi
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RUN_DIR}/eval" "${RUN_DIR}/record/log"
if [[ "${DRY_RUN}" != 1 ]]; then   # B18 실행은 하나만 (DRY_RUN 은 lock 을 잡지 않음)
  exec 8>> "${RUN_DIR}/record/log/${TODO_ID}.run.lock"
  flock -n 8 || { echo "[${TODO_ID}] 다른 ${TODO_ID} 실행이 돌고 있음 (${RUN_DIR}/record/log/${TODO_ID}.run.lock)" >&2; exit 4; }
fi
T_START=$(date +%s); TAG=""
finish() {   # finish <판정> <요약>
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN (${1}): 결과 안 씀"; return 0; }
  printf '{"todo": "%s", "name": "VJS InfoNCE LoRA (Wan2.2, online)", "mode": "%s", "setting": "%s", "tag": "%s", "verdict": "%s", "summary": "%s", "wall_hours": %s, "time": "%s"}\n' \
    "${TODO_ID}" "${MODE}" "${SETTING}" "${TAG}" "$1" "${2//\"/\'}" "$(awk -v s="$(( $(date +%s) - T_START ))" 'BEGIN{printf "%.2f", s/3600}')" "$(date -u +%FT%TZ)" \
    > "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패" >&2; exit 1; }
  echo "[${TODO_ID}] $1: $2 → ${RES_JSON#"${ROOT}"/}"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "$1"; exit "${2:-1}"; }
run() {   # 뒤에서 돌리고 wait (신호에 바로 반응)
  echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0
  "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$!; wait "${pid}"
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
stage() {   # stage <이름> <명령…>: wall 시간 → _runs/…/record/B18_stage_times.csv; 130·143 = 중단
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" "${name}: 신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit "${rc}"; fi
  return ${rc}
}
gpu() {   # GPU 단계: flock (우리 것끼리 순서; 명령이 끝날 때까지 쥠) → 명령. gpu_yield 는 시작 전에 한 번 (아래 ⓪)
  [[ "${DRY_RUN}" == 1 || -z "${GPU_LOCK}" ]] && { "$@"; return; }
  exec 9>> "${GPU_LOCK}" && flock 9 || { echo "[${TODO_ID}] GPU lock 실패: ${GPU_LOCK}" >&2; return 1; }
  "$@"
}
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY}")
echo "[${TODO_ID}] (${MODE}) arms=${ARMS[*]} | train ${NCLIP} clip ${RES} steps ${STEPS} r ${RANK} lr ${LR} seed ${SEED} | split q ${NEG_Q} (ceil) \
| InfoNCE B ${BCLIPS} n_neg ${NNEGB} K ${NPOS} τ ${TAU} λ ${CLMODE} ${CL0} | eval ${EP} seed ${EVAL_SEED} nfe ${NFE} (setting ${SETTING}) | data ${DATA} ($([[ "${DATA_RO}" == 1 ]] && echo "공용, 읽기만" || echo "이 method 것")) \
| rw ${RW_SRC} | run ${RUN_DIR}" | tee -a "${LOG}"
for arm in "${ARMS[@]}"; do echo "[${TODO_ID}] ${arm} → ${MD[${arm}]}" | tee -a "${LOG}"; done
for f in "${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/config.json" "${VP2C}" "${EP}" "${CLIPS_CSV}" "${REF_CSV}" $([[ "${DATA_RO}" == 1 ]] && printf '%s' "${DATA}/manifest.json") \
         "${RW_SRC}/list.csv" "${RW_SRC}/vjs/scores.jsonl" $([[ " ${ARMS[*]} " == *" vjs_infonce_temporal "* ]] && printf '%s' "${RW_SRC}/vjs_shuffle/scores.jsonl"); do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
# 평가 조건 (같은 setting 의 모든 행이 같아야 함) → arm 마다 record/<setting>/gen_cond.txt; 다르면 섞지 않고 멈춤 (다시 쓰는 행은 ⑥ 에서 gen_conf·video·caption·평가기 확인)
COND_TXT="$(printf '%s\n' "wan=${WAN}" "prompts=$(fsha "${EP}")${B18_EVAL_LIMIT:+ first ${B18_EVAL_LIMIT}}" "eval_seed=${EVAL_SEED}" "gen=jepa_reward.gen ${GH}x${GW}x${GT} nfe ${NFE} n_seeds 1 cpu_offload 1" \
  "videophy=${VP1}" "videophy2=${VP2C}")"
for arm in "${ARMS[@]}"; do
  wd_set_dirs "${MD[${arm}]}" "${SETTING}" || exit 2
  c="${RECORD_DIR}/gen_cond.txt"
  if [[ -f "${c}" && "$(< "${c}")" != "${COND_TXT}" ]]; then die "${c} 가 지금 평가 설정과 다름 (섞지 않음)" 2; fi
  [[ "${DRY_RUN}" == 1 ]] || { mkdir -p "${RECORD_DIR}" && printf '%s\n' "${COND_TXT}" > "${c}.tmp" && mv "${c}.tmp" "${c}"; } || die "${c} 저장 실패"
done
# arm → 학습 설정 글 (hp 지문) / hp / LoRA 폴더 (LoRA 자리는 옛 규칙 그대로: ckpt/lora_ckpt/ours/<바탕>/<arm>/B18/<hp>/seed=S)
HP_COMMON="r${RANK}_lr${LR}_steps${STEPS}_clips${NCLIP}_${H}x${W}x${T}"
train_txt() {
  printf '%s\n' "loss=$1" "H=${H}" "W=${W}" "T=${T}" "clips=${NCLIP}" "steps=${STEPS}" "rank=${RANK}" "lr=${LR}" "seed=${SEED}" \
    "clips_csv=$(fsha "${CLIPS_CSV}")" "wan=${WAN}" "data=${DATA}" "split=$(fsha "$(split_of "$1")")" "neg_q=${NEG_Q} ceil" \
    "rw=${RW_SRC} window start T ${JT} stride ${JSTRIDE}" "vjepa=${JM}" "batch_clips=${BCLIPS}" "n_neg_batch=${NNEGB}" "n_pos=${NPOS}" \
    "tau=${TAU}" "lambda_mode=${CLMODE}" "lambda0=${CL0}" "con_window=center T ${CJT} stride ${CJS}" "code=b18_train infonce v3"
}
hp_of() { echo "${HP_COMMON}_B${BCLIPS}n${NNEGB}K${NPOS}_q${NEG_Q}_tau${TAU}_lam${CLMODE}${CL0}_t$(train_txt "$1" | sha256sum | cut -c1-8)"; }
lora_dir() { echo "${ROOT}/ckpt/lora_ckpt/ours/${BASE_NAME}/$1/${TODO_ID}/$(hp_of "$1")/seed=${SEED}"; }
label_of() { echo "ours ($1)"; }
settings_same() {   # settings_same <arm> [nosplit]: 이 method 폴더의 train_settings.txt 가 지금 학습 설정과 같은지 (경로 값·lora_dir 은 빼고 비교; 파일이 없으면 같음)
  local f="${MD[$1]}/record/train/train_settings.txt" drop='^$'
  [[ -f "${f}" ]] || return 0
  [[ "${2:-}" == nosplit ]] && drop='^split='
  [[ "$(wd_norm_settings < "${f}" | grep -Ev "${drop}")" == "$(train_txt "$1" | wd_norm_settings | grep -Ev "${drop}")" ]]
}
# 쓰기 전에 확인: 같은 method 폴더에 다른 학습 설정의 기록이 있으면 섞지 않고 멈춤 (split 파일은 아래 ① 에서 만들므로 여기서는 split 줄만 빼고 비교)
for arm in "${ARMS[@]}"; do
  settings_same "${arm}" nosplit || die "${MD[${arm}]}/record/train/train_settings.txt 가 지금 학습 설정과 다름 (섞지 않음)" 2
done
# 2. [Run]
# ① split (CPU; arm 마다 자기 split 하나를 자기 폴더에. B9 rw 측정을 다시 씀 — 측정 조건은 b18_report 가 condition.json 으로, 목록 stem 은 csv 앞 NCLIP 과 같아야 함)
for arm in "${ARMS[@]}"; do
  X=(); [[ "$(split_kind "${arm}")" == temporal ]] && X=(--scores_shuffle "${RW_SRC}/vjs_shuffle/scores.jsonl")
  stage "split_${arm}" "${PYC[@]}" -m utils_local.physical_aware.b18_report split --list "${RW_SRC}/list.csv" --scores "${RW_SRC}/vjs/scores.jsonl" "${X[@]}" \
      --neg_q "${NEG_Q}" --expect_clips "${CLIPS_CSV}" --expect_n "${NCLIP_N}" --expect_T "${JT}" --expect_stride "${JSTRIDE}" \
      --out "$(split_new "${arm}")" || die "${arm} split 실패"
  [[ "${DRY_RUN}" == 1 ]] || split_commit "${arm}"
done
# ⓪ GPU 양보 확인 한 번 (owner 규칙: 남의 GPU process 를 마지막으로 본 뒤 B18_IDLE_MIN 분)
if [[ "${DRY_RUN}" != 1 && "${GPU_WAIT}" == 1 ]]; then
  source "$(wd_shell check/gpu_yield.sh)" || die "gpu_yield.sh 없음" 3
  echo "[${TODO_ID}] gpu_yield 대기 시작 $(date '+%F %T')" | tee -a "${LOG}"
  IDLE_MIN="${IDLE_MIN_B18}" POLL="${IDLE_INTERVAL}" gpu_yield 2>&1 | tee -a "${LOG}"
fi
# ①b 학습 latent: 이 method 의 캐시를 여기서 만듦 (끝난 clip 은 건너뜀). 공용 캐시 (scale_prepare, DATA_RO=1) 는 읽기만 — manifest 를 다시 쓰지 않음
if [[ "${DATA_RO}" != 1 ]]; then
  stage aux_data gpu "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" "${BB_ARG[@]}" --clips "${CLIPS_CSV}" --root "${ROOT}" --out "${DATA}" \
      --limit "${NCLIP_N}" --H "${H}" --W "${W}" --T "${T}" || die "학습 clip latent 실패"
fi
# ② arm 마다 LoRA (resume.pt 에서 이어 함). LoRA 폴더 = wd_lora_reuse: 같은 method 폴더의 train_settings.txt 가 경로만 다르고 같으면 그 옛 lora_dir
#    (rw 캐시가 옮겨져 hp hash 가 바뀐 경우), 아니면 새 hp. b18_train 이 lock 안에서 공용 manifest stem = csv 앞 NCLIP 인지 먼저 확인
declare -A HP LD
for arm in "${ARMS[@]}"; do
  [[ "${DRY_RUN}" == 1 ]] || settings_same "${arm}" || die "${MD[${arm}]}/record/train/train_settings.txt 의 split 이 지금 split 과 다름 (섞지 않음)" 2
  LD[${arm}]="$(wd_lora_reuse "${MD[${arm}]}" "$(lora_dir "${arm}")" "$(train_txt "${arm}")")"
  HP[${arm}]="$(basename "$(dirname "${LD[${arm}]}")")"
  echo "[${TODO_ID}] ${arm} LoRA → ${LD[${arm}]}" | tee -a "${LOG}"
done
for arm in "${ARMS[@]}"; do
  wd_set_dirs "${MD[${arm}]}" "${SETTING}" || die "${arm} 폴더 조립 실패" 2
  stage "train_${arm}" gpu "${PYE[@]}" -m utils_local.physical_aware.b18_train --loss "${arm}" --ckpt "${WAN}" "${BB_ARG[@]}" ${TRAIN_EXTRA:-} --data "${DATA}" --split "$(split_of "${arm}")" \
      --expect_clips "${CLIPS_CSV}" --expect_n "${NCLIP_N}" --vjepa "${JM}" --batch_clips "${BCLIPS}" --n_neg_batch "${NNEGB}" --n_pos "${NPOS}" --tau "${TAU}" \
      --lambda_mode "${CLMODE}" --lambda0 "${CL0}" --jepa_T "${CJT}" --jepa_stride "${CJS}" --offload_transformer "${OFFLOAD}" \
      --out "${LD[${arm}]}" --log_dir "${TRAIN_RECORD_DIR}" --steps "${STEPS}" --lr "${LR}" --rank "${RANK}" --seed "${SEED}" --stop_after "${B18_STOP_AFTER:-0}" \
      || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
  if [[ "${DRY_RUN}" != 1 && ! -f "${LD[${arm}]}/lora.safetensors" ]]; then
    finish "중단" "${arm} 학습이 step $(tail -1 "${TRAIN_RECORD_DIR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B18_STOP_AFTER; 같은 명령으로 이어서)"; exit 130
  fi
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "${TRAIN_EVAL_DIR}"
    { train_txt "${arm}"; echo "lora_dir=${LD[${arm}]}"; } > "${TRAIN_RECORD_DIR}/train_settings.txt.tmp" \
      && mv "${TRAIN_RECORD_DIR}/train_settings.txt.tmp" "${TRAIN_RECORD_DIR}/train_settings.txt" || die "${arm} train_settings.txt 저장 실패"
  fi
  run "${PYC[@]}" -m utils_local.jepa_reward.plot_loss --log "${TRAIN_RECORD_DIR}/train_log.csv" --arm "${arm}" --copy_to "${TRAIN_EVAL_DIR}" \
      || echo "[${TODO_ID}] ${arm} loss 곡선 건너뜀"
done
# ③ 생성 (B2c_vp10 와 같은 Wan 생성; 끝난 mp4 건너뜀; 영상은 results 에 바로, record/…/gen 은 list·log) ④ VideoPhy · VideoPhy-2
for arm in "${ARMS[@]}"; do
  wd_set_dirs "${MD[${arm}]}" "${SETTING}" || die "${arm} 폴더 조립 실패" 2
  stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" "${BB_ARG[@]}" --prompts "${EP}" --limit_prompts "${B18_EVAL_LIMIT:-0}" --n_seeds 1 --seed0 "${EVAL_SEED}" \
      --out "${RECORD_DIR}/gen" --videos_dir "${RESULTS_DIR}" --H "${GH}" --W "${GW}" --T "${GT}" --nfe "${NFE}" --batch_size "${GEN_BATCH}" --rank "${RANK}" --cpu_offload 1 \
      --lora "${LD[${arm}]}/lora.safetensors" || die "${arm} 생성 실패 (같은 명령으로 이어서)"
  run "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));f=open(sys.argv[2]+'.tmp','w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(sys.argv[2]+'.tmp',sys.argv[2])" \
      "${RECORD_DIR}/gen/list.csv" "${RECORD_DIR}/captions.csv" || die "${arm} caption 목록 실패"
  for b in videophy $([[ "${B18_VP2:-1}" == 1 ]] && echo videophy2); do
    ck="${VP1}"; ed="${EVAL_VP_DIR}"; [[ "${b}" == videophy2 ]] && { ck="${VP2C}"; ed="${EVAL_VP2_DIR}"; }
    stage "${b}_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "${b}" --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" \
        --ckpt "${ck}" --eval_dir "${ed}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${VP_BATCH}" || die "${arm} ${b} 실패"
  done
done
if [[ "${B18_SKIP_TABLE:-0}" == 1 ]]; then   # front-end (arm 하나): probe·표는 건너뜀 (표는 make_table_<model>.sh)
  [[ "${DRY_RUN}" == 1 ]] && { finish x x; echo "[Done] ${TODO_ID} DRY_RUN"; exit 0; }
  finish "완료" "arm ${ARMS[*]} 학습·생성·VideoPhy 끝 (B18_SKIP_TABLE=1: probe·표 없음) | $(for a in "${ARMS[@]}"; do printf '%s ' "${MD[${a}]#"${ROOT}"/}"; done)"; exit 0
fi
# ⑤ 고정 probe (b17_probe, B17 설정) before → 새 LoRA. TAG = arm·hp (실제 LoRA 폴더의 hp)·probe 설정의 지문
TAG="${HP_COMMON}_seed${SEED}_h$(printf '%s\n' "${ARMS[@]}" "${HP[@]}" "probe ${NCLIP} ${PROBE_SIG} ${PROBE_NOISE} ${PROBE_BASE} ${PROBE_BATCH}" | sha256sum | cut -c1-8)"
TD="$(wd_table "${CKPT}" videophy "${SETTING}" "${TODO_ID}" "${TAG}")" || die "표 폴더 조립 실패" 2
PD="$(wd_table "${CKPT}" b17_probe "${SETTING}" "${TODO_ID}" "${TAG}")/record" || die "probe 폴더 조립 실패" 2
ML=(); for arm in "${ARMS[@]}"; do ML+=(--lora "${arm}|${arm}|$(label_of "${arm}")|${LD[${arm}]}/lora.safetensors"); done
stage probe_models "${PYC[@]}" -m utils_local.physical_aware.b18_report models "${ML[@]}" --out "${PD}/models.csv" || die "probe model 목록 실패"
PROBE=(-m utils_local.physical_aware.b17_probe probe --models "${PD}/models.csv" --ckpt "${WAN}" --data "${DATA}" --rows "${PD}/rows"
       --n_clips "${NCLIP_N}" --n_sigma "${PROBE_SIG}" --n_noise "${PROBE_NOISE}" --noise_base "${PROBE_BASE}" --batch_size "${PROBE_BATCH}" --rank "${RANK}")
rc=0
if [[ "${DRY_RUN}" == 1 ]]; then run "${PYC[@]}" "${PROBE[@]}" --status_only 1; rc=10
else "${PYC[@]}" "${PROBE[@]}" --status_only 1 2>&1 | tee -a "${LOG}"; rc=${PIPESTATUS[0]}; fi
case "${rc}" in
  0) echo "[${TODO_ID}] probe 모두 끝남" | tee -a "${LOG}" ;;
  10) stage probe gpu "${PYE[@]}" "${PROBE[@]}" || die "probe 실패" ;;
  *) die "probe 설정 확인 실패 (exit ${rc})" "${rc}" ;;
esac
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TD}" || die "표 폴더 만들기 실패"
stage probe_report "${PYC[@]}" -m utils_local.physical_aware.b17_probe report --models "${PD}/models.csv" --rows "${PD}/rows" --out "${TD}/${TODO_ID}_probe" \
    || die "probe 표 실패"
for arm in "${ARMS[@]}"; do                                    # probe 를 arm 의 자기 split 으로 positive·negative clip 으로 나눔
  sk="$(split_kind "${arm}")"
  stage "probe_split_${sk}" "${PYC[@]}" -m utils_local.physical_aware.b18_report probe --models "${PD}/models.csv" --rows "${PD}/rows" \
      --split "$(split_of "${arm}")" --out "${TD}/${TODO_ID}_probe_split_${sk}" || die "probe positive/negative 표 (${sk}) 실패"
done
# ⑥ 표 (0–1, VideoREPA 4 열 + 범주별): 다시 쓰는 행 + 새 arm. 모든 행이 같은 생성 설정·video·caption·평가기인지 먼저 확인
TA=(); _rest="${EXT_S%;};"                                   # here-string 없이 나눔 (DRY_RUN 에 임시 파일을 만들지 않음)
while [[ -n "${EXT_S}" && -n "${_rest}" ]]; do
  x="${_rest%%;*}"; _rest="${_rest#*;}"
  [[ "${x}" == ?*=?* ]] || die "B18_EXT 항목은 '이름=<폴더>' 꼴이어야 함: '${x}'" 2
  TA+=(--arm "${x}")
done
for arm in "${ARMS[@]}"; do TA+=(--arm "$(label_of "${arm}")=${MD[${arm}]}@${SETTING}"); done
stage table "${PYC[@]}" -m utils_local.physical_aware.b18_report table "${TA[@]}" --prompts "${EP}" --reference "${REF_CSV}" --same 1 --out "${TD}/${TODO_ID}_table" \
    || die "표 실패 (행끼리 평가 조건이 다르면 멈춤)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x x; echo "[Done] ${TODO_ID} DRY_RUN"; exit 0; }
VM="$("${PY}" - "${TD}/${TODO_ID}_table.json" "${TD}/${TODO_ID}_probe_split_vjs.json" "${TD}/${TODO_ID}_probe_split_temporal.json" <<'PY'
import json, os, sys
t = {r["arm"]: r for r in json.load(open(sys.argv[1]))["arms"]}
ps = {sk: ({r["key"]: r for r in json.load(open(p))} if os.path.exists(p) else {}) for sk, p in (("vjs", sys.argv[2]), ("temporal", sys.argv[3]))}
v = t.get("VideoREPA"); ours = {k: r for k, r in t.items() if k in ("ours (vjs_infonce)", "ours (vjs_infonce_temporal)")}
yes = bool(v and ours) and any(o["VideoPhy SA"] > v["VideoPhy SA"] and o["VideoPhy PC"] > v["VideoPhy PC"] for o in ours.values())
f = lambda r: f"SA {r['VideoPhy SA']:.2f} PC {r['VideoPhy PC']:.2f} VP2 SA {r['VideoPhy-2 SA']:.2f} PC {r['VideoPhy-2 PC']:.2f}"
pr = []
for key, sk in (("vjs_infonce", "vjs"), ("vjs_infonce_temporal", "temporal")):     # arm 마다 자기 split 으로 (Codex r1)
    r = ps[sk].get(key)
    if r:
        pr.append(f"{key} (split {sk}) Δpos {r['pos_delta']:+.4f} Δneg {r['neg_delta']:+.4f} Δpos−Δneg {r['delta_pos_minus_neg']:+.4f}")
print(("예" if yes else "아니오") if (v and ours) else "보류 (ours arm 없음)", " | ".join(f"{k}: {f(r)}" for k, r in t.items()) + " | probe " + "; ".join(pr), sep="\t")
PY
)" || die "판정 요약 실패"
IFS=$'\t' read -r v msg <<< "${VM}"
[[ -n "${v}" ]] || die "판정이 비었음"
finish "${v}" "${msg} | 표 ${TD#"${ROOT}"/}/"
echo "[Done] ${TODO_ID} (${MODE}) → ${RES_JSON#"${ROOT}"/}"
