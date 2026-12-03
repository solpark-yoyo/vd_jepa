#!/bin/bash
# 본 결과 — 바탕 모델 두 개 (Wan2.2-TI2V-5B, CogVideoX-5B) 에서 LoRA loss arm 학습 → VideoPhy 344 prompt · seed 42 평가 (offline H100 전용) (B16)
# =====================================================================================================
# Exp: B16 (offline) 바탕 모델마다 arm (B16_ARMS): baseline (학습 없음) · base (L_base 만) · videorepa (VideoREPA TRD, baseline 방법 재학습)
#      · aprx_vjs_loss (L_base + λ·(−근사 VJS)) · vjs_rw (reward 가중 L_base; w = 학습 clip 원본의 정확 VJS (T 16 · 4 fps · center) → n·softmax(z/β),
#      그룹 all, β 1; lora_train/rw_weights.py, online cogvideox_vjs_loss_beats_videorepa.sh 와 같은 꼴) [+ CogVideoX 만 videorepa_released = 작가 공개 VideoREPA_5B LoRA].
#      학습 = lora_train.train --backbone {wan,cogvideox} (같은 clip 목록·step·seed·optimizer), 평가 = VideoPhy (+ VideoPhy-2) 344 prompt × seed 42 (prompt 당 1 영상).
# 목적: 우리 loss 가 바탕 모델 두 개에서 VideoREPA (재학습·공개) 를 이기는지 (사용자 규칙: 판정 = 우리 arm − videorepa)
# 판정 기준: 표 (VideoREPA 표 4 열: VideoPhy SA·PC ≥0.5 %, VideoPhy-2 SA·PC ≥4 %) + 우리 arm − 기준 arm (videorepa 재학습; CogVideoX 는 공개 LoRA 도)
#            4 열 차이 → eval/B16_diff.json (physbench/b16_verdict.py). "예" = 우리 arm 중 하나가 videorepa (재학습) 보다 VideoPhy SA·PC 둘 다 높음.
#            짝 검정은 b9_table 식으로 따로 (이 shell 은 하지 않음)
# 선행: 없음. ckpt: original_ckpt/ours/{Wan2.2-TI2V-5B-Diffusers,CogVideoX-5b}, vjepa2-vitl-fpc64-256, baselines/videorepa/{teacher/VideoMAEv2,released/VideoREPA_5B},
#       evaluator/phyeval/{videocon_physics,videophy_2_auto}. 학습 clip examples/assets/physical_aware/b3c_train_clips.csv (datasets/openvid/pilot_clips).
# Run:     bash shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh     Detach: DETACH=1 …     Dry-run: DRY_RUN=1 …   (4090 에서는 DRY_RUN 만; 끊기면 같은 명령)
# 결과 (workdir 규칙 2026-11-18, shells/others/_paths.sh): setting = <B16_PROMPTSET (기본 vp344; B16_EVAL_LIMIT=n 이면 vpfirst<n>)>_seed42_<H>x<W>x<T>
#            (생성 step 이 공식 50 이 아니면 뒤에 _s<step>; B16_SETTING 으로 통째로 바꿀 수 있음)
#          arm 마다 workdir/<바탕>/<method>/res=…/clips=…/steps=…/lr=…/rank=…[/alpha=…/warmup=…]/batch=…/<method key…>/seed=S/
#            (method: baseline · base · videorepa · aprx_vjs · vjs_rw · videorepa_released; baseline·videorepa_released 는 설정 폴더 없음)
#            {results/<setting>/*.mp4, eval/physical_aware/{videophy,videophy2}/<setting>/, record/<setting>/{gen/ (Wan), gen_conf.json (CogVideoX),
#             captions.csv, <ID>_gen_cond.txt, videophy/}, record/train/{train_log.csv, train_settings.txt (lora_dir)}}
#          표 workdir/<바탕>/_tables/physical_aware/videophy/<setting>/B16/{B16_table.*, B16_diff.json, B16_arms.txt, record/{cond.txt, stage_times.csv, inputs/}}
#          판정·log workdir/<바탕>/_runs/physical_aware/B16/{eval/B16.json, record/log/B16.log}
#          LoRA: 우리 ckpt/lora_ckpt/ours/<바탕>/<loss>/B16/<hp>/seed=S/, VideoREPA 재학습 ckpt/lora_ckpt/baselines/videorepa/<바탕>/B16/<hp>/seed=S/
#          학습 data 캐시: workdir/<바탕>/_data/physical_aware/{latents,rw,repa_teacher}/<이름>/ (datasets/ 에 쓰지 않음; B16_DATA_DIR 로 latent 폴더를 바꿈)
# Env:     image vd-jepa:h100 (B_PYTHON 없으면 _common.sh 가 고름), GPU 1 장 (GPU_LOCK 을 주면 단계마다 flock)
# 생성 설정: Wan = jepa_reward.gen (B9 offline 과 같은 480×832×97, 50 step, guidance 5, 짧은 VideoPhy prompt),
#            CogVideoX = physbench.vrepa_gen (VideoREPA 공식 inference 그대로: 480×720×49, 50 step, guidance 6 dynamic, DPM trailing, 긴 prompt).
# =====================================================================================================
set -o pipefail
SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh"
source "${ROOT}/shells/others/_paths.sh"
cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TOPIC=physical_aware; MODE=offline; DRY_RUN="${DRY_RUN:-0}"; PY="${B_PYTHON:-${PY}}"
env() { command /usr/bin/env "$@"; }
# 1. [Parser] — 값 (모두 환경변수로 덮어씀)
B16_BACKBONES="${B16_BACKBONES:-Wan2.2-TI2V-5B-Diffusers,CogVideoX-5b}"
B16_ARMS="${B16_ARMS:-baseline,base,videorepa,aprx_vjs_loss,vjs_rw}"
B16_EVAL_LIMIT="${B16_EVAL_LIMIT:-0}"; B16_EVAL_SEED="${B16_EVAL_SEED:-42}"; B16_SETTING="${B16_SETTING:-}"   # 비우면 바탕마다 wd_setting 으로
B16_PROMPTSET="${B16_PROMPTSET:-$( (( B16_EVAL_LIMIT > 0 )) && echo "vpfirst${B16_EVAL_LIMIT}" || echo vp344)}"
B16_CLIPS="${B16_CLIPS:-0}"; B16_STEPS="${B16_STEPS:-200}"; B16_BATCH="${B16_BATCH:-1}"; B16_LR="${B16_LR:-1e-4}"; B16_SEED="${B16_SEED:-0}"
B16_PREP_BATCH="${B16_PREP_BATCH:-1}"; B16_GEN_BATCH="${B16_GEN_BATCH:-1}"; B16_VP_BATCH="${B16_VP_BATCH:-8}"; B16_VP2="${B16_VP2:-1}"
B16_VJS_LAMBDA_MODE="${B16_VJS_LAMBDA_MODE:-gradnorm}"; B16_VJS_LAMBDA0="${B16_VJS_LAMBDA0:-0.1}"; B16_VJS_K="${B16_VJS_K:-8}"
B16_VJS_P="${B16_VJS_P:-2}"; B16_VJS_Q="${B16_VJS_Q:-1}"; B16_VJS_SIGN="${B16_VJS_SIGN:-1}"; B16_OFFLOAD="${B16_OFFLOAD:-1}"
B16_COG_OPTIM="${B16_COG_OPTIM:-videorepa}"; B16_COG_WARMUP="${B16_COG_WARMUP:-100}"; B16_COG_BETA2="${B16_COG_BETA2:-0.999}"   # CogVideoX optimizer = 공식 VideoREPA (owner 2026-11-17); Wan 은 옛 AdamW 그대로
B16_REPA_COEF="${B16_REPA_COEF:-0.5}"; B16_REPA_MARGIN="${B16_REPA_MARGIN:-0.1}"
B16_RW_BETA="${B16_RW_BETA:-1.0}"; B16_RW_SIGN="${B16_RW_SIGN:-1}"; B16_RW_GROUP="${B16_RW_GROUP:-all}"           # vjs_rw (online cogvideox_vjs_loss_beats_videorepa.sh 와 같은 값)
B16_RW_JT="${B16_RW_JT:-16}"; B16_RW_FPS="${B16_RW_FPS:-4}"; B16_RW_WINDOW="${B16_RW_WINDOW:-center}"; B16_RW_JBATCH="${B16_RW_JBATCH:-1}"
#   바탕 모델별 값 (key = ckpt 폴더 이름). Wan = B9 offline 값, CogVideoX = VideoREPA 공식 (multigpu_VideoREPA_5B_lora.sh·generate.py).
#   V-JEPA 창: Wan 97 frame (24 fps) → 16 장 stride 6; CogVideoX 49 frame (8 fps) → 16 장 stride 3 (가운데 48 frame).
#   해상도·frame·생성 step 은 B16_{WAN,COG}_{H,W,T,STEPS} 로 바꿀 수 있음 (공식 값이 아니면 B16_SETTING 뒤에 붙어 폴더가 갈림).
declare -A H=([Wan2.2-TI2V-5B-Diffusers]="${B16_WAN_H:-480}" [CogVideoX-5b]="${B16_COG_H:-480}") W=([Wan2.2-TI2V-5B-Diffusers]="${B16_WAN_W:-832}" [CogVideoX-5b]="${B16_COG_W:-720}")
declare -A T=([Wan2.2-TI2V-5B-Diffusers]="${B16_WAN_T:-97}" [CogVideoX-5b]="${B16_COG_T:-49}") RANK=([Wan2.2-TI2V-5B-Diffusers]=16 [CogVideoX-5b]=128)
declare -A NSTEP=([Wan2.2-TI2V-5B-Diffusers]="${B16_WAN_STEPS:-50}" [CogVideoX-5b]="${B16_COG_STEPS:-50}") OFFICIAL=([Wan2.2-TI2V-5B-Diffusers]=480x832x97_s50 [CogVideoX-5b]=480x720x49_s50)
declare -A ALPHA=([Wan2.2-TI2V-5B-Diffusers]="" [CogVideoX-5b]=64) BBK=([Wan2.2-TI2V-5B-Diffusers]=wan [CogVideoX-5b]=cogvideox)
declare -A JSTRIDE=([Wan2.2-TI2V-5B-Diffusers]=6 [CogVideoX-5b]=3) REPA_LAYER=([Wan2.2-TI2V-5B-Diffusers]="${B16_REPA_LAYER:-13}" [CogVideoX-5b]="${B16_REPA_LAYER:-18}")
declare -A REPA_DS=([Wan2.2-TI2V-5B-Diffusers]="${B16_REPA_DS:-1}" [CogVideoX-5b]="${B16_REPA_DS:-3}")   # B16_REPA_LAYER·B16_REPA_DS = 고른 바탕 모델 모두에 (front-end 는 하나만 고름)
JT=16
# front-end 용 (2026-11-18, shells/offline/exp_main/_rows/{baselines,ours}/*_{wan,cogvideox}.sh): B16_SKIP_TABLE=1 = arm 의 학습·생성·평가까지만
#   (표·판정 없음, 표 폴더 record/cond.txt 안 씀 — arm 마다 record/<setting>/B16_gen_cond.txt 가 조건을 지킴; 비교 표 = make_table_<model>.sh),
#   B16_NO_AUTO_RELEASED=1 = CogVideoX 에 videorepa_released 를 저절로 더하지 않음, B16_RUN_ID = 판정·log 자리 (wd_run; 기본 B16). LoRA 자리 ID 는 B16 그대로.
B16_SKIP_TABLE="${B16_SKIP_TABLE:-0}"; B16_NO_AUTO_RELEASED="${B16_NO_AUTO_RELEASED:-0}"; RUN_ID="${B16_RUN_ID:-${TODO_ID}}"
_wd_name ID "${RUN_ID}" || exit 2
CKO="${ROOT}/ckpt/original_ckpt"
JM="${MODEL_KEY:-${CKO}/vjepa2-vitl-fpc64-256}"
TEACH="${B16_REPA_TEACHER_CKPT:-${CKO}/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth}"
RELEASED="${B16_RELEASED:-${CKO}/baselines/videorepa/released/VideoREPA_5B}"
VP1="${B16_VIDEOPHY_CKPT:-${CKO}/evaluator/phyeval/videocon_physics}"; VP2="${B16_VIDEOPHY2_CKPT:-${CKO}/evaluator/phyeval/videophy_2_auto}"
CLIPS_CSV="${B16_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
EP="${B16_EVAL_PROMPTS:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}"
FFMPEG="${B16_FFMPEG:-$(command -v ffmpeg || true)}"
GPU_LOCK="${GPU_LOCK-}"
set -f; BBS=(${B16_BACKBONES//,/ }); ARMS0=(${B16_ARMS//,/ }); set +f          # here-string 없이 (DRY_RUN 에 임시 파일 안 만듦; Codex r1)
(( ${#BBS[@]} > 0 && ${#ARMS0[@]} > 0 )) || { echo "[${TODO_ID}] B16_BACKBONES·B16_ARMS 가 비었음" >&2; exit 2; }
[[ -z "${B16_SETTING}" ]] || _wd_name setting "${B16_SETTING}" || exit 2     # 폴더 이름 하나 (workdir 밖으로 나가지 않게; Codex r1)
_wd_name prompts "${B16_PROMPTSET}" || exit 2
[[ "${B16_RW_WINDOW}" =~ ^(center|start)$ && "${B16_RW_GROUP}" =~ ^(all|caption)$ && "${B16_RW_JT}" =~ ^[0-9]+$ && "${B16_RW_FPS}" =~ ^[0-9.]+$ \
   && "${B16_RW_BETA}" =~ ^[0-9.eE+-]+$ && "${B16_RW_SIGN}" =~ ^-?[0-9.]+$ && "${B16_RW_JBATCH}" =~ ^[0-9]+$ ]] \
  || { echo "[${TODO_ID}] B16_RW_* 값이 잘못됨 (window center|start, group all|caption, 숫자)" >&2; exit 2; }   # 경로에 들어가는 값 검증 (Codex r2)
NCLIP="${B16_CLIPS/#0/all}"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
gpu() { if [[ -n "${GPU_LOCK}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}")
LOG0="$(wd_run "${BBS[0]}" "${RUN_ID}")/record/log/${RUN_ID}_detach.log"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  mkdir -p "$(dirname "${LOG0}")"
  DETACH=0 setsid nohup bash "${SELF}" "$@" >> "${LOG0}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID} $(date -u +%FT%TZ) ${LOG0}" >> "${ROOT}/workdir/run.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (log ${LOG0})"; exit 0
fi
LOG=/dev/null
run() { echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$!; wait "${pid}"; }
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
T_START=$(date +%s); RES_JSON=""
finish() {   # finish <판정> <요약> (바탕 모델 하나 단위; DRY_RUN 은 안 씀)
  [[ "${DRY_RUN}" == 1 || -z "${RES_JSON}" ]] && { echo "[${TODO_ID}] ${1}: ${2}"; return 0; }
  printf '{"todo": "%s", "name": "본 결과 (바탕 모델 2 개)", "mode": "%s", "backbone": "%s", "verdict": "%s", "summary": "%s", "wall_hours": %s, "time": "%s"}\n' \
    "${TODO_ID}" "${MODE}" "${BB:-}" "$1" "${2//\"/\'}" "$(awk -v s="$(( $(date +%s) - T_START ))" 'BEGIN{printf "%.2f", s/3600}')" "$(date -u +%FT%TZ)" \
    > "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패 (${RES_JSON})" >&2; exit 1; }
  echo "[${TODO_ID}] ${BB:-}: $1 — $2"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "$1"; exit "${2:-1}"; }
check_train_settings() {   # check_train_settings <record/train 폴더> <학습 설정 글>: 같은 method 폴더에 다른 학습 설정의 기록이 있으면 쓰기 전에 멈춤 (경로 값은 빼고 비교)
  local f="$1/train_settings.txt"
  [[ -f "${f}" ]] || return 0
  [[ "$(wd_norm_settings < "${f}")" == "$(printf '%s\n' "$2" | wd_norm_settings)" ]] && return 0
  if [[ "${DRY_RUN}" == 1 ]]; then echo "[${TODO_ID}] 경고 (DRY_RUN): ${f#"${ROOT}"/} 의 학습 설정이 지금과 다름 → 실제 실행이면 멈춤"; return 0; fi
  die "${f#"${ROOT}"/} 의 학습 설정이 지금과 다름 (폴더 key 에 없는 값이 바뀜; 기록을 섞지 않음)" 2
}
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
stage() {   # stage <이름> <명령…>: wall 시간 → record/stage_times.csv; python exit 130 = 중단
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" "${name}: 신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit "${rc}"; fi
  return ${rc}
}
loss_of() { case "$1" in baseline|videorepa_released) echo "";; videorepa) echo repa;; *) echo "$1";; esac; }
rw_frame() {   # rw_frame <backend> <학습 frame 수>: CogVideoX 는 VJS 를 학습 frame 안에서 잼 (사용자 지정 2026-11-18). Wan 은 옛 측정 그대로
  if [[ "$1" == cogvideox ]]; then local s=$(( $2 / B16_RW_JT > 0 ? $2 / B16_RW_JT : 1 )); RW_TAG="trainT$2s${s}"; RW_FRAME=(--stride "${s}" --train_T "$2")
  else RW_TAG="fps${B16_RW_FPS}"; RW_FRAME=(--fps "${B16_RW_FPS}"); fi
}
DATA_KIND_ROOT() { dirname "$(wd_data "$1" "$2" x)"; }   # 학습 data 캐시 부모 (이름에 '=' (T=…) 가 있어 wd_data 의 이름 검사를 피함)
put_cond() {   # put_cond <파일> <글>: 있으면 같아야 함 (다르면 섞지 않고 멈춤), 없으면 tmp → rename
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then
    die "$1 이 지금 설정과 다름 (섞지 않음; 다른 B16_SETTING): $(diff <(printf '%s\n' "$2") "$1" | head -4 | tr '\n' ' ')" 2
  fi
  [[ "${DRY_RUN}" == 1 ]] || { mkdir -p "$(dirname "$1")" && printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; } || die "$1 쓰기 실패"
}
stage_inputs() {   # stage_inputs <arm>: videophy·videophy2 json·per_video csv → 표 폴더 record/inputs/<arm>/ 사본 (bench 마다 eval 폴더가 달라서; tmp → rename)
  local d="${TABLE_DIR}/record/inputs/$1" f src
  mkdir -p "${d}" || return 1
  for f in videophy.json videophy_per_video.csv videophy2.json videophy2_per_video.csv; do
    src="${A_EVP[$1]}/${f}"; [[ "${f}" == videophy2* ]] && src="${A_EVP2[$1]}/${f}"
    if [[ -f "${src}" ]]; then cp -p "${src}" "${d}/${f}.tmp" && mv -f "${d}/${f}.tmp" "${d}/${f}" || return 1
    elif [[ -f "${d}/${f}" ]]; then mv -f "${d}/${f}" "${d}/${f}.stale" || return 1; fi   # 이번 평가에 없는 bench 의 옛 사본은 표에서 뺌 (지우지 않음)
  done
}
# 2. [Run] — 바탕 모델마다
for BB in "${BBS[@]}"; do
  [[ -n "${BBK[${BB}]:-}" ]] || die "모르는 바탕 모델: ${BB} (Wan2.2-TI2V-5B-Diffusers, CogVideoX-5b)" 2
  K="${BBK[${BB}]}"; CK="${CKO}/ours/${BB}"; h="${H[${BB}]}"; w="${W[${BB}]}"; t="${T[${BB}]}"; r="${RANK[${BB}]}"; al="${ALPHA[${BB}]}"
  ARMS=("${ARMS0[@]}"); [[ "${K}" == cogvideox && "${B16_NO_AUTO_RELEASED}" != 1 && " ${ARMS[*]} " != *" videorepa_released "* ]] && ARMS+=(videorepa_released)
  [[ "${K}" == wan && " ${ARMS[*]} " == *" videorepa_released "* ]] && die "videorepa_released 는 CogVideoX 만 (공개 LoRA 는 CogVideoX-5B 용)" 2
  RES="${h}x${w}x${t}_s${NSTEP[${BB}]}"
  if [[ "${K}" == cogvideox ]]; then (( h % 16 == 0 && w % 16 == 0 && (t - 1) % 8 == 0 )) || die "CogVideoX: H·W 16 배수, T = 8N+1 (지금 ${RES})" 2
  else (( (t - 1) % 4 == 0 )) || die "Wan: T = 4N+1 (지금 ${RES})" 2; fi
  SETTING="${B16_SETTING}"
  if [[ -z "${SETTING}" ]]; then
    SETTING="$(wd_setting "${B16_PROMPTSET}" "${B16_EVAL_SEED}" 1 "${h}x${w}x${t}")" || exit 2
    [[ "${NSTEP[${BB}]}" != 50 ]] && SETTING+="_s${NSTEP[${BB}]}"                                 # 공식 50 step 과 섞이지 않게
  fi
  TABLE_DIR="$(wd_table "${BB}" videophy "${SETTING}" "${TODO_ID}")" || exit 2; RUN_DIR="$(wd_run "${BB}" "${RUN_ID}")" || exit 2
  ST="${TABLE_DIR}/record/stage_times.csv"
  RES_JSON="${RUN_DIR}/eval/${RUN_ID}.json"; LOG="${RUN_DIR}/record/log/${RUN_ID}.log"; [[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
  # 학습 latent 폴더: clip 수·clip csv 지문마다 따로 (다른 실행이 같은 manifest 를 갱신하지 않게; Codex r2) — workdir/<바탕>/_data/physical_aware/latents/
  DSFX="clips${NCLIP}_csv$(fsha "${CLIPS_CSV}" | cut -c1-8)"
  if [[ "${K}" == wan ]]; then DATA="$(DATA_KIND_ROOT "${BB}" latents)/wan22_${h}x${w}_T=${t}_${DSFX}"   # datasets/ 에 쓰지 않음 (Codex r3)
  else DATA="$(DATA_KIND_ROOT "${BB}" latents)/cogvideox_${h}x${w}_T=${t}_${DSFX}"; fi
  DATA="${B16_DATA_DIR:-${DATA}}"
  # arm → method 폴더 (shells/others/_paths.sh 의 key 순서). 공통 = 학습 설정, method key = loss 별 hp
  COMMON_KV=("res=${h}x${w}x${t}" "clips=${NCLIP}" "steps=${B16_STEPS}" "lr=${B16_LR}" "rank=${r}" "batch=${B16_BATCH}" "seed=${B16_SEED}")
  [[ -n "${al}" ]] && COMMON_KV+=("alpha=${al}")
  [[ "${K}" == cogvideox ]] && COMMON_KV+=("warmup=${B16_COG_WARMUP}")
  declare -A MD=() A_RES=() A_EVP=() A_EVP2=() A_REC=() A_TREC=() A_TEV=()
  for arm in "${ARMS[@]}"; do
    case "$(loss_of "${arm}")" in
      "") KV=();;
      repa) KV=("${COMMON_KV[@]}" teacher=VideoMAEv2 "layer=${REPA_LAYER[${BB}]}" "ds=${REPA_DS[${BB}]}" "coef=${B16_REPA_COEF}" "margin=${B16_REPA_MARGIN}");;
      aprx_vjs_loss) KV=("${COMMON_KV[@]}" "lam_mode=${B16_VJS_LAMBDA_MODE}" "lam=${B16_VJS_LAMBDA0}" "topk=${B16_VJS_K}" "jT=${JT}" "js=${JSTRIDE[${BB}]}");;
      vjs_rw) KV=("${COMMON_KV[@]}" "beta=${B16_RW_BETA}" "sign=${B16_RW_SIGN}" "group=${B16_RW_GROUP}" "jT=${B16_RW_JT}");;
      *) KV=("${COMMON_KV[@]}");;
    esac
    md="$(wd_method_dir "${BB}" "${arm}" "${KV[@]}")" || exit 2
    wd_set_dirs "${md}" "${SETTING}" || exit 2
    MD[${arm}]="${md}"; A_RES[${arm}]="${RESULTS_DIR}"; A_EVP[${arm}]="${EVAL_VP_DIR}"; A_EVP2[${arm}]="${EVAL_VP2_DIR}"; A_REC[${arm}]="${RECORD_DIR}"
    A_TREC[${arm}]="${TRAIN_RECORD_DIR}"; A_TEV[${arm}]="${TRAIN_EVAL_DIR}"
  done
  NEED=("${CK}/model_index.json" "${VP1}/config.json" "${EP}")   # 고른 arm 이 실제로 쓰는 입력만
  for arm in "${ARMS[@]}"; do
    case "${arm}" in
      base) NEED+=("${CLIPS_CSV}");;
      videorepa) NEED+=("${CLIPS_CSV}" "${TEACH}");;
      aprx_vjs_loss|vjs_rw) NEED+=("${CLIPS_CSV}" "${JM}/model.safetensors");;
      videorepa_released) NEED+=("${RELEASED}/pytorch_lora_weights.safetensors");;
    esac
  done
  for f in "${NEED[@]}"; do
    [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
  done
  [[ "${K}" == cogvideox && ! -x "${FFMPEG}" && "${DRY_RUN}" != 1 ]] && die "ffmpeg 없음 (B16_FFMPEG; vrepa_gen 공식 인코딩)" 3
  # vjs_rw: 학습 clip 원본 영상 내용 지문 (읽기만) → cond·rw 폴더 이름에
  SRC_FP=none; RW_COND="off"
  if [[ " ${ARMS[*]} " == *" vjs_rw "* || "${B16_SKIP_TABLE}" != 1 ]]; then   # 표를 만들면 표 cond.txt 가 arm 묶음에 따라 달라지지 않게 늘 계산
    SRC_FP="$("${PY}" -c "import csv,hashlib,os,sys
h=hashlib.sha256(); rows=list(csv.DictReader(open(sys.argv[1]))); n=int(sys.argv[3])
for r in (rows[:n] if n > 0 else rows):
    p=os.path.join(sys.argv[2],r['path']); h.update(r['path'].encode()); h.update(r['caption'].encode())
    h.update(hashlib.sha256(open(p,'rb').read()).digest() if os.path.exists(p) else b'missing')
print(h.hexdigest()[:8])" "${CLIPS_CSV}" "${ROOT}" "${B16_CLIPS}" 2> /dev/null)" || SRC_FP=none
    rw_frame "${K}" "${t}"; RW_COND="T${B16_RW_JT} ${RW_TAG} ${B16_RW_WINDOW} g${B16_RW_GROUP} b${B16_RW_BETA} s${B16_RW_SIGN} src${SRC_FP}"
  fi
  # 같은 setting 폴더의 B16 실행은 하나만 (조건 확인부터 끝까지; Codex r1)
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "${TABLE_DIR}/record" "${RUN_DIR}/eval" "${RUN_DIR}/record/log"; exec 8>> "${TABLE_DIR}/record/${TODO_ID}.${B16_RUN_ID:-${TODO_ID}}.run.lock"   # method 별 실행은 GPU 를 나눠 동시에 돎
    flock -n 8 || { echo "[${TODO_ID}] ${TABLE_DIR} 를 쓰는 다른 ${TODO_ID} 실행이 돌고 있음" >&2; exit 4; }
  fi
  # 출력을 바꾸는 설정 전부 → record/cond.txt (다르면 섞지 않고 멈춤; 다른 B16_SETTING 으로)
  COND_TXT="$(printf '%s\n' "backbone=${BB}" "ckpt=${CK}" "eval_prompts=$(fsha "${EP}")" "eval_limit=${B16_EVAL_LIMIT}" "eval_seed=${B16_EVAL_SEED}" \
    "train=${h}x${w}x${t} clips=${B16_CLIPS} csv=$(fsha "${CLIPS_CSV}") steps=${B16_STEPS} batch=${B16_BATCH} lr=${B16_LR} rank=${r} alpha=${al} seed=${B16_SEED}" \
    "vjs=${B16_VJS_LAMBDA_MODE} ${B16_VJS_LAMBDA0} k${B16_VJS_K} p${B16_VJS_P} q${B16_VJS_Q} s${B16_VJS_SIGN} jT${JT} js${JSTRIDE[${BB}]} vjepa=${JM}" \
    "repa=VideoMAEv2 ${TEACH} L${REPA_LAYER[${BB}]} ds${REPA_DS[${BB}]} c${B16_REPA_COEF} m${B16_REPA_MARGIN}" "released=${RELEASED}" \
    "videophy=${VP1}" "videophy2=${VP2} vp2=${B16_VP2}" "gen=${RES} gen_batch=${B16_GEN_BATCH}" "rw=${RW_COND}" "optim=$([[ "${K}" == cogvideox ]] && echo "${B16_COG_OPTIM} warmup ${B16_COG_WARMUP} beta2 ${B16_COG_BETA2}" || echo wan_adamw_wd0)")"
  [[ "${B16_SKIP_TABLE}" == 1 ]] || put_cond "${TABLE_DIR}/record/cond.txt" "${COND_TXT}"
  arm_cond() {   # arm_cond <arm>: 그 arm 의 생성 결과를 바꾸는 입력·설정만 (다른 arm 을 같이 돌렸는지와 무관; Codex r2)
    printf '%s\n' "backbone=${BB}" "ckpt=${CK}" "eval_prompts=$(fsha "${EP}")" "eval_limit=${B16_EVAL_LIMIT}" "eval_seed=${B16_EVAL_SEED}" \
      "videophy=${VP1}" "videophy2=${VP2} vp2=${B16_VP2}" "gen=${RES} gen_batch=${B16_GEN_BATCH}"
    case "$1" in baseline) return 0;; videorepa_released) echo "released=${RELEASED}"; return 0;; esac
    printf '%s\n' "train=${h}x${w}x${t} clips=${B16_CLIPS} csv=$(fsha "${CLIPS_CSV}") steps=${B16_STEPS} batch=${B16_BATCH} lr=${B16_LR} rank=${r} alpha=${al} seed=${B16_SEED}" \
      "optim=$([[ "${K}" == cogvideox ]] && echo "${B16_COG_OPTIM} warmup ${B16_COG_WARMUP} beta2 ${B16_COG_BETA2}" || echo wan_adamw_wd0)"
    case "$1" in
      videorepa) echo "repa=VideoMAEv2 ${TEACH} L${REPA_LAYER[${BB}]} ds${REPA_DS[${BB}]} c${B16_REPA_COEF} m${B16_REPA_MARGIN}";;
      aprx_vjs_loss) echo "vjs=${B16_VJS_LAMBDA_MODE} ${B16_VJS_LAMBDA0} k${B16_VJS_K} p${B16_VJS_P} q${B16_VJS_Q} s${B16_VJS_SIGN} jT${JT} js${JSTRIDE[${BB}]} vjepa=${JM}";;
      vjs_rw) echo "rw=${RW_COND}";;
    esac
  }
  echo "[${TODO_ID}] (${MODE}) ${BB} (${K}) arms=${ARMS[*]} | train ${NCLIP} clip ${h}×${w}×${t} steps ${B16_STEPS} r ${r} a ${al:-=r} | eval ${EP} limit ${B16_EVAL_LIMIT} seed ${B16_EVAL_SEED} | setting ${SETTING} | 표 ${TABLE_DIR} | data ${DATA}" | tee -a "${LOG}"
  for arm in "${ARMS[@]}"; do echo "[${TODO_ID}]   ${arm} → ${MD[${arm}]#"${ROOT}"/}" | tee -a "${LOG}"; done
  # ① 학습 latent (끝난 clip 건너뜀)
  _need_prep=0; for arm in "${ARMS[@]}"; do case "${arm}" in baseline|videorepa_released) ;; *) _need_prep=1;; esac; done      # 학습하는 arm 이 있을 때만
  if (( _need_prep == 0 )); then :
  elif [[ "${K}" == wan ]]; then
    stage "prep" gpu "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${CK}" --clips "${CLIPS_CSV}" --root "${ROOT}" --out "${DATA}" \
        --limit "${B16_CLIPS}" --H "${h}" --W "${w}" --T "${t}" || die "학습 latent 실패"
  else
    stage "prep" gpu "${PYE[@]}" -m utils_local.lora_train.cogvideox prep --ckpt "${CK}" --clips "${CLIPS_CSV}" --root "${ROOT}" --out "${DATA}" \
        --limit "${B16_CLIPS}" --H "${h}" --W "${w}" --T "${t}" --batch_size "${B16_PREP_BATCH}" || die "학습 latent 실패"
  fi
  # ①b vjs_rw 가중치: 학습 clip 원본 (OpenVid) 의 정확 VJS → w (lora_train/rw_weights.py; 측정은 video 단위 resume).
  #    폴더 = latent 폴더 · 원본 영상 내용 지문 · 측정 설정 · 그룹마다 따로 (영상·설정이 바뀌면 다시 잼); 가중치 파일 이름에 β·sign.
  RW_W=""
  if [[ " ${ARMS[*]} " == *" vjs_rw "* ]]; then
    rw_frame "${K}" "${t}"; RW_DIR="$(DATA_KIND_ROOT "${BB}" rw)/$(basename "${DATA}")_v${SRC_FP}_T${B16_RW_JT}_${RW_TAG}_${B16_RW_WINDOW}_g${B16_RW_GROUP}"
    RW_W="${RW_DIR}/weights_score_b${B16_RW_BETA}_s${B16_RW_SIGN}.csv"
    stage "rw_list" env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}" -m utils_local.lora_train.rw_weights list --data "${DATA}" --clips "${CLIPS_CSV}" \
        --group "${B16_RW_GROUP}" --out "${RW_DIR}/list.csv" || die "rw 학습 clip 목록 실패"
    stage "rw_vjs" gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B16_RW_JT}" "${RW_FRAME[@]}" --window "${B16_RW_WINDOW}" \
        --batch_size "${B16_RW_JBATCH}" --data_root "${ROOT}" --list "${RW_DIR}/list.csv" --save_emb 0 --out "${RW_DIR}/vjs" || die "rw 학습 clip 정확 VJS 실패"
    stage "rw_weights" env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}" -m utils_local.lora_train.rw_weights weights --list "${RW_DIR}/list.csv" \
        --scores "${RW_DIR}/vjs/scores.jsonl" --mode score --beta "${B16_RW_BETA}" --sign "${B16_RW_SIGN}" --out "${RW_W}" || die "rw 가중치 실패"
  fi
  # ② arm 마다 LoRA (resume.pt 에서 이어 함)
  OPTX=(); [[ "${K}" == cogvideox ]] && OPTX=(--cog_optim "${B16_COG_OPTIM}" --warmup_steps "${B16_COG_WARMUP}" --cog_beta2 "${B16_COG_BETA2}")
  HP_COMMON="r${r}${al:+_a${al}}_lr${B16_LR}_bs${B16_BATCH}_steps${B16_STEPS}_clips${NCLIP}_${h}x${w}x${t}"
  declare -A LD=()
  for arm in "${ARMS[@]}"; do
    l="$(loss_of "${arm}")"; [[ -z "${l}" ]] && continue
    # 학습 식별 글 = 이 arm 의 학습 입력·설정만 (평가 prompt·seed·평가기·생성 설정과 다른 arm 의 값은 넣지 않음: 평가만 바꿔도 다시 학습하지 않게; Codex layout r1)
    X=(); XT=""; TRAIN_TXT="$(printf '%s\n' "loss=${l}" "backbone=${BB}" "ckpt=${CK}" "data=${DATA}" \
      "train=${h}x${w}x${t} clips=${B16_CLIPS} csv=$(fsha "${CLIPS_CSV}") steps=${B16_STEPS} batch=${B16_BATCH} lr=${B16_LR} rank=${r} alpha=${al} seed=${B16_SEED}" \
      "optim=$([[ "${K}" == cogvideox ]] && echo "${B16_COG_OPTIM} warmup ${B16_COG_WARMUP} beta2 ${B16_COG_BETA2}" || echo wan_adamw_wd0)")"
    case "${l}" in
      repa) X=(--teacher_cache "$(DATA_KIND_ROOT "${BB}" repa_teacher)/$(basename "${DATA}")_VideoMAEv2_ds${REPA_DS[${BB}]}" --repa_teacher VideoMAEv2 --repa_teacher_ckpt "${TEACH}" --repa_layer "${REPA_LAYER[${BB}]}" --repa_ds "${REPA_DS[${BB}]}"
               --repa_margin "${B16_REPA_MARGIN}" --lambda_mode fixed --lambda0 "${B16_REPA_COEF}" --clip_root "${ROOT}" --vjepa "${JM}")
             XT="repa=VideoMAEv2 ${TEACH} L${REPA_LAYER[${BB}]} ds${REPA_DS[${BB}]} c${B16_REPA_COEF} m${B16_REPA_MARGIN}";;
      aprx_vjs_loss) X=(--vjepa "${JM}" --k "${B16_VJS_K}" --p "${B16_VJS_P}" --q "${B16_VJS_Q}" --sign "${B16_VJS_SIGN}" --jepa_T "${JT}"
               --jepa_stride "${JSTRIDE[${BB}]}" --offload_transformer "${B16_OFFLOAD}" --lambda_mode "${B16_VJS_LAMBDA_MODE}" --lambda0 "${B16_VJS_LAMBDA0}")
             XT="vjs=${B16_VJS_LAMBDA_MODE} ${B16_VJS_LAMBDA0} k${B16_VJS_K} p${B16_VJS_P} q${B16_VJS_Q} s${B16_VJS_SIGN} jT${JT} js${JSTRIDE[${BB}]} vjepa=${JM}";;
      vjs_rw) X=(--rw_weights "${RW_W}")
             XT="rw=$(fsha "${RW_W}") b${B16_RW_BETA} s${B16_RW_SIGN} g${B16_RW_GROUP} T${B16_RW_JT} ${RW_TAG} ${B16_RW_WINDOW} src${SRC_FP}";;
      base) ;;
      *) die "B16 에 없는 arm: ${arm}" 2;;
    esac
    TXT="$(printf '%s\n' "${TRAIN_TXT}" "${XT}")"
    hp="${HP_COMMON}_t$(printf '%s\n' "${TXT}" | sha256sum | cut -c1-8)"
    if [[ "${l}" == repa ]]; then NEW_LD="${ROOT}/ckpt/lora_ckpt/baselines/videorepa/${BB}/${TODO_ID}/${hp}/seed=${B16_SEED}"
    else NEW_LD="${ROOT}/ckpt/lora_ckpt/ours/${BB}/${l}/${TODO_ID}/${hp}/seed=${B16_SEED}"; fi
    check_train_settings "${A_TREC[${arm}]}" "${TXT}"
    LD[${arm}]="$(wd_lora_reuse "${MD[${arm}]}" "${NEW_LD}" "${TXT}")"     # 자리를 옮겨 hash 만 바뀐 경우 옛 LoRA (record/train/train_settings.txt)
    [[ "${LD[${arm}]}" != "${NEW_LD}" ]] && echo "[${TODO_ID}] ${arm}: 옛 LoRA 폴더를 씀: ${LD[${arm}]#"${ROOT}"/}" | tee -a "${LOG}"
    for j in "${LD[${arm}]}/lora.safetensors.json" "${LD[${arm}]}/pytorch_lora_weights.safetensors.json" "${LD[${arm}]}/conf.json"; do
      if [[ -f "${j}" ]] && ! grep -qF "\"${DATA}\"" "${j}"; then
        echo "[${TODO_ID}] 경고: ${j#"${ROOT}"/} 의 학습 data 경로가 지금 DATA 와 다름 → train.py 가 멈춤. B16_DATA_DIR=<옛 latent 폴더> 로 주거나 owner 결정" | tee -a "${LOG}" >&2; break
      fi
    done
    stage "train_${arm}" gpu "${PYE[@]}" -m utils_local.lora_train.train --backbone "${K}" --loss "${l}" --ckpt "${CK}" ${TRAIN_EXTRA:-} --data "${DATA}" --out "${LD[${arm}]}" \
        --steps "${B16_STEPS}" --batch_size "${B16_BATCH}" --lr "${B16_LR}" --rank "${r}" ${al:+--lora_alpha "${al}"} --seed "${B16_SEED}" "${OPTX[@]}" \
        --log_dir "${A_TREC[${arm}]}" "${X[@]}" || die "${arm} LoRA 학습 실패 (같은 명령으로 이어서)"
    [[ "${DRY_RUN}" == 1 ]] || { { echo "${TXT}"; echo "lora_dir=${LD[${arm}]}"; } > "${A_TREC[${arm}]}/train_settings.txt.tmp" \
                                   && mv "${A_TREC[${arm}]}/train_settings.txt.tmp" "${A_TREC[${arm}]}/train_settings.txt"; } || die "train_settings 저장 실패"
  done
  # ③ 생성 (끝난 mp4 건너뜀; 영상은 results 에 바로) → results/<prompt_name>/, captions → record/<prompt_name>/<N>/captions.csv
  for arm in "${ARMS[@]}"; do
    l="$(loss_of "${arm}")"; run mkdir -p "${A_RES[${arm}]}" "${A_REC[${arm}]}"
    put_cond "${A_REC[${arm}]}/${TODO_ID}_gen_cond.txt" "$(arm_cond "${arm}"; echo "lora_dir=${LD[${arm}]:-}")"
    if [[ "${K}" == wan ]]; then
      G="${A_REC[${arm}]}/gen"
      stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${CK}" --prompts "${EP}" --limit_prompts "${B16_EVAL_LIMIT}" --n_seeds 1 \
          --seed0 "${B16_EVAL_SEED}" --out "${G}" --videos_dir "${A_RES[${arm}]}" --H "${h}" --W "${w}" --T "${t}" --nfe "${NSTEP[${BB}]}" --batch_size "${B16_GEN_BATCH}" --rank "${r}" --cpu_offload 1 \
          ${l:+--lora "${LD[${arm}]}/lora.safetensors"} || die "${arm} 생성 실패"
      run "${PYE[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));f=open(sys.argv[2]+'.tmp','w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(sys.argv[2]+'.tmp',sys.argv[2])" \
          "${G}/list.csv" "${A_REC[${arm}]}/captions.csv" || die "${arm} caption 목록 실패"
    else
      case "${arm}" in baseline) LP=""; LA=64; LR_=128;; videorepa_released) LP="${RELEASED}"; LA=64; LR_=128;; *) LP="${LD[${arm}]}"; LA="${al}"; LR_="${r}";; esac
      stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.vrepa_gen gen --model_path "${CK}" --lora_path "${LP}" --lora_alpha "${LA}" --lora_rank "${LR_}" \
          --prompts "${EP}" --limit "${B16_EVAL_LIMIT}" --seed "${B16_EVAL_SEED}" --height "${h}" --width "${w}" --num_frames "${t}" \
          --steps "${NSTEP[${BB}]}" --out_videos "${A_RES[${arm}]}" --record_dir "${A_REC[${arm}]}" \
          --batch_size "${B16_GEN_BATCH}" --offload none --encoder ffmpeg --ffmpeg "${FFMPEG}" || die "${arm} 생성 실패"
    fi
  done
  # ④ VideoPhy (+ VideoPhy-2): 끝난 video 건너뜀
  TA=()
  for arm in "${ARMS[@]}"; do
    stage "videophy_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${A_RES[${arm}]}" \
        --captions "${A_REC[${arm}]}/captions.csv" --ckpt "${VP1}" --eval_dir "${A_EVP[${arm}]}" --record_dir "${A_REC[${arm}]}/videophy" \
        --batch_size "${B16_VP_BATCH}" || die "${arm} VideoPhy 실패"
    if [[ "${B16_VP2}" == 1 ]]; then
      stage "videophy2_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${A_RES[${arm}]}" \
          --captions "${A_REC[${arm}]}/captions.csv" --ckpt "${VP2}" --eval_dir "${A_EVP2[${arm}]}" --record_dir "${A_REC[${arm}]}/videophy" \
          --batch_size "${B16_VP_BATCH}" || die "${arm} VideoPhy-2 실패"
    fi
    run stage_inputs "${arm}" || die "${arm} 표 입력 사본 실패"
    TA+=(--arm "${arm}=${TABLE_DIR}/record/inputs/${arm}")
  done
  if [[ "${B16_SKIP_TABLE}" == 1 ]]; then
    [[ "${DRY_RUN}" == 1 ]] || finish "완료 (표 없음)" "$(IFS=,; echo "${ARMS[*]}") 학습·생성·평가 끝 (setting ${SETTING}); 비교 표 = make_table_<model>.sh"
    continue
  fi
  if [[ "${DRY_RUN}" != 1 ]]; then
    { for arm in "${ARMS[@]}"; do echo "${arm}	${MD[${arm}]#"${ROOT}"/}	${LD[${arm}]:-}"; done; } > "${TABLE_DIR}/${TODO_ID}_arms.txt.tmp" \
      && mv "${TABLE_DIR}/${TODO_ID}_arms.txt.tmp" "${TABLE_DIR}/${TODO_ID}_arms.txt" || die "B16_arms.txt 쓰기 실패"
  fi
  stage table "${PYE[@]}" -m utils_local.physbench.vrepa_table "${TA[@]}" --out "${TABLE_DIR}/${TODO_ID}_table" || die "표 실패"
  # ⑤ 판정: 우리 arm − 기준 arm 의 4 열 차이 (physbench/b16_verdict.py) → eval/B16_diff.json
  REFS="videorepa"; [[ "${K}" == cogvideox ]] && REFS="videorepa,videorepa_released"
  stage verdict "${PYE[@]}" -m utils_local.physbench.b16_verdict "${TABLE_DIR}/${TODO_ID}_table.csv" "${REFS}" "${TABLE_DIR}/${TODO_ID}_diff.json" || die "판정 실패"
  if [[ "${DRY_RUN}" != 1 ]]; then
    v="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" "${TABLE_DIR}/${TODO_ID}_diff.json")" || die "판정 json 읽기 실패"
    finish "${v}" "$(tail -n +2 "${TABLE_DIR}/${TODO_ID}_table.csv" | tr '\n' ';') | 차이 ${TABLE_DIR#"${ROOT}"/}/${TODO_ID}_diff.json"
  fi
done
echo "[Done] ${TODO_ID} (${MODE}) ${BBS[*]}"
