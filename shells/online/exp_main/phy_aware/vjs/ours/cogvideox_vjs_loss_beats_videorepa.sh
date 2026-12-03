#!/bin/bash
# CogVideoX-5B LoRA loss arm 비교 (B16)
# B16 (online): CogVideoX-5B LoRA loss arm 비교 — 4090 에서 낮춘 해상도 (owner 지정 384×576×25), VideoREPA 평가 방식 (VideoPhy 10 prompt · seed 42)
# =====================================================================================================
# Exp: B16 online (최소 비교 설정). 학습 data = OpenVid clip 8 개 (examples/assets/physical_aware/b3c_train_clips.csv 앞 8 = Wan B9 online clips8 과 같은 규칙)
#      → cogvideox prep <H>×<W>×<T> latent (clip 수·csv 지문별 폴더). arm (B16_ARMS) 마다 같은 clip·step·seed·optimizer 로 LoRA:
#        base (L_base = VideoREPA 공식 v-pred DDPM 목표만) · videorepa (VideoREPA TRD, 공식 기본: VideoMAEv2 ViT-B, layer 18, ds 3, coef 0.5, margin 0.1)
#        · aprx_vjs_loss (L_base + λ·(−근사 VJS); V-JEPA 2 rSVD k 8 p 2 q 1, λ gradnorm 0.1)
#        · vjs_rw (reward-weighted L_base; w = 학습 clip 의 정확 VJS → n·softmax(z/β), 그룹 all, β 1).
#      LoRA r 128 · alpha 64 (backend 기본 = 공식), lr 1e-4, batch 1, steps 40 (Wan B9 online 과 같음; owner 2026-11-18 "최대한 빠르게"), seed 0; optimizer = 공식 VideoREPA (AdamW wd 1e-4, β2 0.999,
#      WarmupDecayLR; warmup 은 online 길이에 맞춰 10 % = 4 step). 더 큰 설정 (clip·step·480×720×49) 은 offline shell 에만.
#      평가 = VideoREPA 공식 inference (physbench/vrepa_gen: guidance 6 dynamic, DPM trailing, 긴 prompt, 50 step, seed 42) <H>×<W>×<T>,
#      prompt 10 개 (examples/assets/physical_aware/prompts_vp10.txt = 옛 B2c_vp10/record/prompts_vp10.txt 사본) → VideoPhy · VideoPhy-2.
#      표에는 같은 setting 의 B15 행 baseline (CogVideoX-5B, LoRA 없음) · videorepa_released (공개 LoRA) 를 다시 생성하지 않고 넣음
#      (B15 gen_conf 가 이번 생성 설정과 LoRA 빼고 같은지 먼저 확인; 다르면 멈춤).
# 목적: CogVideoX-5B 에서 우리 loss arm 이 VideoREPA (재학습) 를 이기는지 online 작은 규모로 봄 (사용자 규칙: 판정 = 우리 arm − videorepa)
# 판정 기준: 표 (VideoREPA 표 4 열: VideoPhy SA·PC ≥0.5 %, VideoPhy-2 SA·PC ≥4 %) + physbench/b16_verdict:
#            "예" = 우리 arm (aprx_vjs_loss·vjs_rw) 중 하나가 videorepa (재학습) 보다 VideoPhy SA·PC 둘 다 높음; 10 prompt 라 참고 수준
# 선행: B15 online (같은 setting: workdir/CogVideoX-5b/{baseline,videorepa_released}/…, 표 폴더 _tables/…/<setting>/B15/record/cond.txt), prompt 목록.
#       ckpt: original_ckpt/ours/CogVideoX-5b, vjepa2-vitl-fpc64-256, baselines/videorepa/teacher/VideoMAEv2, evaluator/phyeval/{videocon_physics,videophy_2_auto}
# Run:     bash shells/online/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh       Detach: DETACH=1 …       Dry-run: DRY_RUN=1 …   (끊기면 같은 명령으로 이어서)
# 결과 (workdir 규칙 2026-11-18, shells/others/_paths.sh): setting = vp10_seed42_<H>x<W>x<T>
#          arm 마다 workdir/CogVideoX-5b/<method>/res=<HxWxT>/clips=<n>/steps=<s>/lr=<lr>/rank=<r>/alpha=<a>/warmup=<w>/batch=<b>/<method key…>/seed=<S>/
#            method key: base 없음 · videorepa teacher=VideoMAEv2/layer/ds/coef/margin · aprx_vjs lam(/lam_mode 가 gradnorm 아니면)/topk/jT/js · vjs_rw beta/sign/group/jT(=RW_JT)
#            {results/<setting>/*.mp4, eval/physical_aware/{videophy,videophy2}/<setting>/, eval/train/loss_curve_*,
#             record/<setting>/{gen_conf.json, timing.csv, captions.csv, prompts_used.csv, <ID>_gen_cond.txt, videophy/}, record/train/{train_log.csv, train_settings.txt (lora_dir·code 지문)}}
#          표 workdir/CogVideoX-5b/_tables/physical_aware/videophy/<setting>/B16/{B16_table.*, B16_diff.json, B16_train_loss.*, B16_arms.txt,
#            record/{B16_cond.txt, B16_stage_times.csv, B16.run.lock, inputs/<method>/}}   (inputs = 표 python 이 한 폴더에서 읽는 per_video csv 사본)
#          판정·log workdir/CogVideoX-5b/_runs/physical_aware/B16/{eval/B16.json, record/log/B16.log}
#          학습 data 캐시 workdir/CogVideoX-5b/_data/physical_aware/{latents,rw,repa_teacher}/<이름>/   (B16_DATA_DIR 로 latent 폴더를 바꿀 수 있음)
#          LoRA: 우리 ckpt/lora_ckpt/ours/CogVideoX-5b/<loss>/B16/<hp>/seed=S/, VideoREPA 재학습 ckpt/lora_ckpt/baselines/videorepa/CogVideoX-5b/B16/<hp>/seed=S/
#            (자리 규칙은 그대로; 이미 학습한 LoRA 는 record/train/train_settings.txt 의 lora_dir 로 찾음 = wd_lora_reuse)
# Env:     4090 공용, conda env vd. GPU 규칙 (owner 2026-11-18 "b"): 남의 GPU process (cwd 가 vd_jepa·vd_pgml 밖) 를 마지막으로 본 뒤 30 분이 지나야
#          GPU 단계 시작 (shells/others/check/gpu_yield.sh, 공유 기록 ~/tmp/gpu_foreign_last_seen); 우리 것 (주제 A·B) 끼리는 flock ${GPU_LOCK}
#          (기본 ~/tmp/gpu4090.lock) 순서만. lock 을 잡은 뒤 확인하고 단계가 끝날 때까지 쥠. 다른 process 는 건드리지 않음.
# =====================================================================================================
set -o pipefail
SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh"
source "${ROOT}/shells/others/_paths.sh"
cd "${ROOT}" || exit 1
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TOPIC=physical_aware; MODE=online; DRY_RUN="${DRY_RUN:-0}"
export PYTHONNOUSERSITE=1
[[ -w "${TMPDIR:-/tmp}" ]] || export TMPDIR="${HOME}/tmp"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TMPDIR}" 2> /dev/null        # DRY_RUN 은 아무 폴더도 만들지 않음 (Codex r1)
PY="${B_PYTHON:-${HOME}/anaconda3/envs/vd/bin/python}"; [[ -x "${PY}" ]] || PY="$(pick_python)"
# 1. [Parser] — 값 (모두 환경변수로 덮어씀) 과 폴더 조립 (여기 한 곳)
H="${B16_H:-384}"; W="${B16_W:-576}"; T="${B16_T:-25}"
(( H % 16 == 0 && W % 16 == 0 && (T - 1) % 8 == 0 )) || { echo "[${TODO_ID}] H·W 는 16 의 배수, T = 8N+1 (지금 ${H}×${W}×${T})" >&2; exit 2; }
ARMS_S="${B16_ARMS:-base,videorepa,aprx_vjs_loss,vjs_rw}"
NCLIP="${B16_CLIPS:-8}"; STEPS="${B16_STEPS:-40}"; WARMUP="${B16_WARMUP:-$(( STEPS / 10 ))}"; BATCH="${B16_BATCH:-1}"
RANK="${B16_RANK:-128}"; ALPHA="${B16_ALPHA:-64}"; LR="${B16_LR:-1e-4}"; SEED="${B16_SEED:-0}"; BETA2="${B16_COG_BETA2:-0.999}"
(( NCLIP > 0 )) || { echo "[${TODO_ID}] B16_CLIPS > 0 (online 은 앞 n clip)" >&2; exit 2; }
PREP_BATCH="${B16_PREP_BATCH:-1}"
VJS_LMODE="${B16_VJS_LAMBDA_MODE:-gradnorm}"; VJS_L0="${B16_VJS_LAMBDA0:-0.1}"; VJS_K="${B16_VJS_K:-8}"; VJS_P="${B16_VJS_P:-2}"; VJS_Q="${B16_VJS_Q:-1}"
VJS_SIGN="${B16_VJS_SIGN:-1}"; VJS_JT="${B16_VJS_JT:-12}"; VJS_JS="${B16_VJS_JSTRIDE:-2}"; OFFLOAD="${B16_OFFLOAD:-1}"   # 25 frame (8 fps) 안 12 장 stride 2 = 4 fps (V-JEPA 2 사전학습 fps)
REPA_LAYER="${B16_REPA_LAYER:-18}"; REPA_DS="${B16_REPA_DS:-3}"; REPA_COEF="${B16_REPA_COEF:-0.5}"; REPA_MARGIN="${B16_REPA_MARGIN:-0.1}"
RW_BETA="${B16_RW_BETA:-1.0}"; RW_SIGN="${B16_RW_SIGN:-1}"; RW_GROUP="${B16_RW_GROUP:-all}"
RW_JT="${B16_RW_JT:-16}"; RW_FPS="${B16_RW_FPS:-4}"; RW_WIN="${B16_RW_WINDOW:-center}"; RW_JBATCH="${B16_RW_JBATCH:-1}"   # 학습 clip 원본의 정확 VJS (B1 식 T 16, 4 fps)
EVAL_SEED="${B16_EVAL_SEED:-42}"; GEN_STEPS="${B16_GEN_STEPS:-50}"; GEN_BATCH="${B16_GEN_BATCH:-1}"; GEN_OFFLOAD="${B16_GEN_OFFLOAD:-model}"
VP_BATCH="${B16_VP_BATCH:-4}"; VP_CHUNK="${B16_VP_CHUNK:-5}"; VP2="${B16_VP2:-1}"
IDLE_MIN_B16="${B16_IDLE_MIN:-30}"; IDLE_INTERVAL="${B16_IDLE_INTERVAL:-60}"; GPU_WAIT="${B16_GPU_WAIT:-1}"
GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"
CKO="${ROOT}/ckpt/original_ckpt"
BASE="${B16_BASE:-${CKO}/ours/CogVideoX-5b}"; BASE_NAME="$(basename "${BASE}")"
JM="${MODEL_KEY:-${CKO}/vjepa2-vitl-fpc64-256}"
TEACH="${B16_REPA_TEACHER_CKPT:-${CKO}/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth}"
VP1="${B16_VIDEOPHY_CKPT:-${CKO}/evaluator/phyeval/videocon_physics}"; VP2C="${B16_VIDEOPHY2_CKPT:-${CKO}/evaluator/phyeval/videophy_2_auto}"
CLIPS_CSV="${B16_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
EP="${B16_EVAL_PROMPTS:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}"
EVAL_LIMIT="${B16_EVAL_LIMIT:-0}"; [[ "${EVAL_LIMIT}" =~ ^[0-9]+$ ]] || { echo "[B16] B16_EVAL_LIMIT 은 0 이상의 정수: ${EVAL_LIMIT}" >&2; exit 2; }   # 0 = prompt 파일 전체
FFMPEG="${B16_FFMPEG:-$(command -v ffmpeg || ls "${HOME}"/anaconda3/envs/*/bin/ffmpeg 2> /dev/null | head -1)}"   # B15 와 같은 찾기 (작가 영상과 같은 libx264)
SETTING="${B16_SETTING:-$(wd_setting vp10 "${EVAL_SEED}" 1 "${H}x${W}x${T}")}"; _wd_name setting "${SETTING}" || exit 2
TABLE_DIR="$(wd_table "${BASE_NAME}" videophy "${SETTING}" "${TODO_ID}")" || exit 2
B15_TABLE_DIR="$(wd_table "${BASE_NAME}" videophy "${SETTING}" B15)" || exit 2
# front-end 용 (2026-11-18, shells/online/exp_main/_rows/{baselines,ours}/*_cogvideox.sh): B16_SKIP_TABLE=1 = arm 의 학습·생성·평가까지만
#   (B15 행 다시 쓰기 확인·표·판정 없음; 비교 표 = make_full_table_cogvideox.sh), B16_RUN_ID = 판정·log 자리 (wd_run; 기본 B16). LoRA 자리 ID 는 B16 그대로.
B16_SKIP_TABLE="${B16_SKIP_TABLE:-0}"; RUN_ID="${B16_RUN_ID:-${TODO_ID}}"
RUN_DIR="$(wd_run "${BASE_NAME}" "${RUN_ID}")" || exit 2
REUSE=("baseline=CogVideoX-5B" "videorepa_released=VideoREPA-5B_released")   # 표 이름=B15 arm (method 폴더 = wd_method; 생성·평가는 B15)
[[ "${B16_SKIP_TABLE}" == 1 ]] && REUSE=()
RELEASED="${B16_RELEASED:-${CKO}/baselines/videorepa/released/VideoREPA_5B}"
LOG="${RUN_DIR}/record/log/${RUN_ID}.log"; RES_JSON="${RUN_DIR}/eval/${RUN_ID}.json"; ST="${TABLE_DIR}/record/${TODO_ID}_stage_times.csv"
INPUTS="${TABLE_DIR}/record/inputs"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# 학습 data 캐시 (workdir/<ckpt>/_data/physical_aware/<kind>/<이름>). 이름에 '=' 가 있어 (T=25) wd_data 의 이름 검사를 피해 부모 폴더만 받음.
DATA_KIND_ROOT() { dirname "$(wd_data "${BASE_NAME}" "$1" x)"; }
DATA="${B16_DATA_DIR:-$(DATA_KIND_ROOT latents)/cogvideox_${H}x${W}_T=${T}_clips${NCLIP}_csv$(fsha "${CLIPS_CSV}" | cut -c1-8)}"
# 학습 clip 원본 내용 지문 (csv 앞 NCLIP 줄의 영상 파일 sha256; 읽기만) → rw 폴더 이름에 (영상이 바뀌면 VJS 를 다시 잼; Codex r2)
SRC_FP="$("${PY}" -c "import csv,hashlib,os,sys
h=hashlib.sha256()
for r in list(csv.DictReader(open(sys.argv[1])))[:int(sys.argv[3])]:
    p=os.path.join(sys.argv[2],r['path']); h.update(r['path'].encode()); h.update(r['caption'].encode())
    h.update(hashlib.sha256(open(p,'rb').read()).digest() if os.path.exists(p) else b'missing')
print(h.hexdigest()[:8])" "${CLIPS_CSV}" "${ROOT}" "${NCLIP}" 2> /dev/null)" || SRC_FP=none
RW_S=$(( T / RW_JT > 0 ? T / RW_JT : 1 ))     # VJS 를 재는 frame = 학습 frame 안에서 고름 (학습 T 장을 RW_S 간격으로)
RW_DIR="$(DATA_KIND_ROOT rw)/$(basename "${DATA}")_v${SRC_FP}_T${RW_JT}_trainT${T}s${RW_S}_${RW_WIN}_g${RW_GROUP}"     # 설정·원본 영상마다 따로 (Codex r1·r2)
RW_W="${RW_DIR}/weights_score_b${RW_BETA}_s${RW_SIGN}.csv"
TEACH_CACHE="$(DATA_KIND_ROOT repa_teacher)/$(basename "${DATA}")_VideoMAEv2_ds${REPA_DS}"
set -f; ARMS=(${ARMS_S//,/ }); set +f            # here-string 없이 (DRY_RUN 에 임시 파일 안 만듦; Codex r2)
(( ${#ARMS[@]} > 0 )) || { echo "[${TODO_ID}] B16_ARMS 가 비었음" >&2; exit 2; }
loss_of() { case "$1" in videorepa) echo repa;; base|aprx_vjs_loss|vjs_rw) echo "$1";; *) echo "";; esac; }
for arm in "${ARMS[@]}"; do [[ -n "$(loss_of "${arm}")" ]] || { echo "[${TODO_ID}] B16 online 에 없는 arm: ${arm} (base, videorepa, aprx_vjs_loss, vjs_rw)" >&2; exit 2; }; done
# arm → workdir method 폴더 (설정 key 순서는 shells/others/_paths.sh). 공통 = 학습 설정 전부 (B16 hp 이름의 앞부분과 같은 값), method key = loss 별 hp
COMMON_KV=("res=${H}x${W}x${T}" "clips=${NCLIP}" "steps=${STEPS}" "lr=${LR}" "rank=${RANK}" "alpha=${ALPHA}" "warmup=${WARMUP}" "batch=${BATCH}" "seed=${SEED}")
arm_kv() {
  case "$(loss_of "$1")" in
    repa) echo "teacher=VideoMAEv2 layer=${REPA_LAYER} ds=${REPA_DS} coef=${REPA_COEF} margin=${REPA_MARGIN}";;
    aprx_vjs_loss) echo "lam_mode=${VJS_LMODE} lam=${VJS_L0} topk=${VJS_K} jT=${VJS_JT} js=${VJS_JS}";;
    vjs_rw) echo "beta=${RW_BETA} sign=${RW_SIGN} group=${RW_GROUP} jT=${RW_JT}";;
    *) echo "";;
  esac
}
declare -A MD=() A_RES=() A_EVP=() A_EVP2=() A_REC=() A_TREC=() A_TEV=()
set_arm_dirs() {   # set_arm_dirs <key> <method 폴더>
  wd_set_dirs "$2" "${SETTING}" || return 2
  MD[$1]="$2"; A_RES[$1]="${RESULTS_DIR}"; A_EVP[$1]="${EVAL_VP_DIR}"; A_EVP2[$1]="${EVAL_VP2_DIR}"; A_REC[$1]="${RECORD_DIR}"
  A_TREC[$1]="${TRAIN_RECORD_DIR}"; A_TEV[$1]="${TRAIN_EVAL_DIR}"
}
for arm in "${ARMS[@]}"; do
  set -f; md="$(wd_method_dir "${BASE_NAME}" "${arm}" "${COMMON_KV[@]}" $(arm_kv "${arm}"))" || exit 2; set +f
  set_arm_dirs "${arm}" "${md}" || exit 2
done
for kv in "${REUSE[@]}"; do set_arm_dirs "${kv#*=}" "$(wd_method_dir "${BASE_NAME}" "${kv#*=}")" || exit 2; done
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  mkdir -p "$(dirname "${LOG}")"
  DETACH=0 setsid nohup bash "${SELF}" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID}_online $(date -u +%FT%TZ) ${LOG}" >> "${ROOT}/workdir/run.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (log ${LOG})"; exit 0
fi
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TABLE_DIR}/record" "${RUN_DIR}/eval" "${RUN_DIR}/record/log"
if [[ "${DRY_RUN}" != 1 ]]; then   # 같은 setting 의 B16 online 실행은 하나만 (조건 확인부터 표까지; Codex r2)
  exec 8>> "${TABLE_DIR}/record/${TODO_ID}.run.lock"
  flock -n 8 || { echo "[${TODO_ID}] 같은 setting 의 다른 ${TODO_ID} 실행이 돌고 있음 (${TABLE_DIR}/record/${TODO_ID}.run.lock)" >&2; exit 4; }
fi
T_START=$(date +%s); TAG=""
finish() {   # finish <판정> <요약>
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN (${1}): 결과 안 씀"; return 0; }
  printf '{"todo": "%s", "name": "CogVideoX-5B LoRA loss 비교 (online)", "mode": "%s", "setting": "%s", "tag": "%s", "verdict": "%s", "summary": "%s", "wall_hours": %s, "time": "%s"}\n' \
    "${TODO_ID}" "${MODE}" "${SETTING}" "${TAG}" "$1" "${2//\"/\'}" "$(awk -v s="$(( $(date +%s) - T_START ))" 'BEGIN{printf "%.2f", s/3600}')" "$(date -u +%FT%TZ)" \
    > "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패 (${RES_JSON})" >&2; exit 1; }
  echo "[${TODO_ID}] $1: $2 → ${RES_JSON#"${ROOT}"/}"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "$1"; exit "${2:-1}"; }
check_train_settings() {   # check_train_settings <record/train 폴더> <학습 설정 글>: 같은 method 폴더에 다른 학습 설정의 기록이 있으면 쓰기 전에 멈춤 (경로 값은 빼고 비교)
  local f="$1/train_settings.txt"
  [[ -f "${f}" ]] || return 0
  [[ "$(wd_norm_settings < "${f}")" == "$(printf '%s\n' "$2" | wd_norm_settings)" ]] && return 0
  if [[ "${DRY_RUN}" == 1 ]]; then echo "[${TODO_ID}] 경고 (DRY_RUN): ${f#"${ROOT}"/} 의 학습 설정이 지금과 다름 → 실제 실행이면 멈춤"; return 0; fi
  die "${f#"${ROOT}"/} 의 학습 설정이 지금과 다름 (폴더 key 에 없는 값이 바뀜; 기록을 섞지 않음)" 2
}
run() {   # 뒤에서 돌리고 wait (신호에 바로 반응)
  echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0
  "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$!; wait "${pid}"
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
stage() {   # stage <이름> <명령…>: wall 시간 → 표 폴더 record/B16_stage_times.csv; 130·143 = 중단
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" "${name}: 신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit "${rc}"; fi
  return ${rc}
}
GY="$(wd_shell check/gpu_yield.sh)" || die "gpu_yield.sh 없음" 3
source "${GY}"       # owner GPU 규칙 "b" (2026-11-18): 남의 GPU process 를 마지막으로 본 뒤 30 분 (vd_jepa·vd_pgml 것은 우리 것)
gpu() {   # GPU 단계 (run 의 subshell 안): flock 을 잡고 (우리 것끼리 순서) → gpu_yield (남의 process 가 30 분 안 보일 때까지) → 명령.
          #   lock fd 9 는 명령이 끝날 때까지 쥠
  [[ "${DRY_RUN}" == 1 ]] && { "$@"; return; }
  if [[ -n "${GPU_LOCK}" ]]; then exec 9>> "${GPU_LOCK}" && flock 9 || { echo "[${TODO_ID}] GPU lock 실패: ${GPU_LOCK}" >&2; return 1; }; fi
  if [[ "${GPU_WAIT}" == 1 ]]; then IDLE_MIN="${IDLE_MIN_B16}" POLL="${IDLE_INTERVAL}" gpu_yield || { echo "[${TODO_ID}] gpu_yield 실패" >&2; return 1; }; fi
  "$@"
}
put_cond() {   # put_cond <파일> <글>: 있으면 같아야 함 (다르면 섞지 않고 멈춤), 없으면 tmp → rename
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then
    die "$1 이 지금 설정과 다름 (섞지 않음; 다른 B16_SETTING): $(diff <(printf '%s\n' "$2") "$1" | head -4 | tr '\n' ' ')" 2
  fi
  [[ "${DRY_RUN}" == 1 ]] || { mkdir -p "$(dirname "$1")" && printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; } || die "$1 쓰기 실패"
}
stage_inputs() {   # stage_inputs <key> <inputs 이름>: videophy·videophy2 의 json·per_video csv (+ train_log.csv) 를 표 입력 폴더 inputs/<이름>/ 로 사본
                   #   (tmp → rename; bench 마다 eval 폴더가 다르고, method 폴더 경로의 '=' 가 표 python 의 "이름=폴더" 나누기와 겹쳐서)
  local d="${INPUTS}/$2" f src
  mkdir -p "${d}" || return 1
  for f in videophy.json videophy_per_video.csv videophy2.json videophy2_per_video.csv; do
    src="${A_EVP[$1]}/${f}"; [[ "${f}" == videophy2* ]] && src="${A_EVP2[$1]}/${f}"
    if [[ -f "${src}" ]]; then cp -p "${src}" "${d}/${f}.tmp" && mv -f "${d}/${f}.tmp" "${d}/${f}" || return 1
    elif [[ -f "${d}/${f}" ]]; then mv -f "${d}/${f}" "${d}/${f}.stale" || return 1; fi   # 이번 평가에 없는 bench 의 옛 사본은 표에서 뺌 (지우지 않고 .stale)
  done
  if [[ -f "${A_TREC[$1]}/train_log.csv" ]]; then cp -p "${A_TREC[$1]}/train_log.csv" "${d}/train_log.csv.tmp" && mv -f "${d}/train_log.csv.tmp" "${d}/train_log.csv" || return 1; fi
}
in_name() { case "$1" in CogVideoX-5B|VideoREPA-5B_released) wd_method "$1";; *) echo "$1";; esac; }   # inputs/ 아래 이름 (표 python 의 '=' 나누기에 안전)
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
echo "[${TODO_ID}] (${MODE}) arms=${ARMS[*]} | train ${NCLIP} clip ${H}×${W}×${T} steps ${STEPS} warmup ${WARMUP} r ${RANK} a ${ALPHA} lr ${LR} seed ${SEED} | eval ${EP} seed ${EVAL_SEED} gen ${GEN_STEPS} step | setting ${SETTING} | 표 ${TABLE_DIR} | data ${DATA} | python ${PY}" | tee -a "${LOG}"
for k in "${ARMS[@]}" "${REUSE[@]#*=}"; do echo "[${TODO_ID}]   ${k} → ${MD[${k}]#"${ROOT}"/}" | tee -a "${LOG}"; done
NEED=("${BASE}/model_index.json" "${VP1}/config.json" "${EP}" "${CLIPS_CSV}" "${FFMPEG:-ffmpeg 없음 (B16_FFMPEG)}")   # 고른 arm 이 실제로 쓰는 입력만
[[ " ${ARMS[*]} " == *" videorepa "* ]] && NEED+=("${TEACH}")
[[ " ${ARMS[*]} " == *" aprx_vjs_loss "* || " ${ARMS[*]} " == *" vjs_rw "* ]] && NEED+=("${JM}/model.safetensors")
for f in "${NEED[@]}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
[[ "${VP2}" == 1 && ! -d "${VP2C}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2C}" 3
# 평가 조건 (같은 setting 의 모든 행이 같아야 함) → 표 폴더 record/B16_cond.txt; 다르면 섞지 않고 멈춤. B15 표 폴더 record/cond.txt 와 prompt·평가기도 맞춰 봄.
COND_TXT="$(printf '%s\n' "base=${BASE}" "prompts=$(fsha "${EP}")" "eval_seed=${EVAL_SEED}" "gen=${H}x${W}x${T} steps ${GEN_STEPS} vrepa_gen offload ${GEN_OFFLOAD}" \
  "videophy=${VP1}" "videophy2=${VP2C} vp2=${VP2}" "encoder=ffmpeg libx264 crf23")"
(( EVAL_LIMIT > 0 )) && COND_TXT+=$'\n'"eval_limit=${EVAL_LIMIT}"   # 0 (기본) 은 줄을 더하지 않음: 옮겨 온 옛 B16_cond.txt 와 같게
if [[ "${DRY_RUN}" != 1 && "${B16_SKIP_TABLE}" != 1 ]]; then
  B15C="${B15_TABLE_DIR}/record/cond.txt"
  [[ -f "${B15C}" ]] || die "B15 의 ${B15C} 없음 (다시 쓸 행의 평가 조건을 모름)" 3
  for kv in "prompts=$(fsha "${EP}")" "videophy=${VP1}" "videophy2=${VP2C}" "vp2=${VP2}" "H=${H}" "W=${W}" "T=${T}"; do
    grep -qxF "${kv}" "${B15C}" || die "B15 cond.txt 에 '${kv}' 가 없음 (B15 행과 평가 조건이 다름)" 2
  done
  grep -q '^steps=' "${B15C}" && ! grep -qxF "steps=${GEN_STEPS}" "${B15C}" && die "B15 생성 step 이 ${GEN_STEPS} 이 아님" 2
fi
put_cond "${TABLE_DIR}/record/B16_cond.txt" "${COND_TXT}"
# eval_check 는 --limit 이 없음 (physbench 고정) → limit 이 있으면 앞 N prompt 만 담은 목록을 넘김 (생성의 --limit N 과 같은 prompt)
EP_CHECK="${EP}"
if (( EVAL_LIMIT > 0 )); then
  EP_CHECK="${RUN_DIR}/record/eval_prompts_first${EVAL_LIMIT}.txt"
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "$(dirname "${EP_CHECK}")" && grep -m "${EVAL_LIMIT}" . "${EP}" > "${EP_CHECK}.tmp" && mv "${EP_CHECK}.tmp" "${EP_CHECK}" || die "앞 ${EVAL_LIMIT} prompt 목록 실패"
  fi
fi
GEN_ARGS=(--prompts "${EP}" --limit "${EVAL_LIMIT}" --seed "${EVAL_SEED}" --height "${H}" --width "${W}" --num_frames "${T}" --steps "${GEN_STEPS}"
          --batch_size "${GEN_BATCH}" --offload "${GEN_OFFLOAD}" --encoder ffmpeg --ffmpeg "${FFMPEG}")
# ⓪ 다시 쓰는 B15 행의 생성 설정이 이번 arm 생성과 같은지 (CPU; LoRA 만 다름) + 평가 결과가 완전한지 (표 입력 사본으로)
for kv in "${REUSE[@]}"; do
  d="${kv#*=}"; lp=""; [[ "${d}" == VideoREPA-5B_released ]] && lp="${RELEASED}"
  run "${PYC[@]}" -m utils_local.physbench.b16_online reuse_check --ref "${A_REC[${d}]}/gen_conf.json" --lora_path "${lp}" \
      -- --model_path "${BASE}" --lora_path "${lp}" --lora_alpha 64 --lora_rank 128 "${GEN_ARGS[@]}" || die "B15 행 ${d} 를 다시 쓸 수 없음 (생성 설정이 다름)" 2
  run stage_inputs "${d}" "$(in_name "${d}")" || die "${d} 표 입력 사본 실패"
  run "${PYC[@]}" -m utils_local.physbench.b16_online eval_check --eval_dir "${INPUTS}/$(in_name "${d}")" --record_dir "${A_REC[${d}]}/videophy" \
      --videos "${A_RES[${d}]}" --captions "${A_REC[${d}]}/captions.csv" --vp1 "${VP1}" --vp2 "$([[ "${VP2}" == 1 ]] && echo "${VP2C}")" --prompts "${EP_CHECK}" --seed "${EVAL_SEED}" \
      || die "B15 행 ${d} 의 평가 결과가 완전하지 않음 (영상·caption·평가기 지문)" 2
done
# 2. [Run]
# ① 학습 latent (끝난 clip 건너뜀)
stage prep gpu "${PYE[@]}" -m utils_local.lora_train.cogvideox prep --ckpt "${BASE}" --clips "${CLIPS_CSV}" --root "${ROOT}" --out "${DATA}" \
    --limit "${NCLIP}" --H "${H}" --W "${W}" --T "${T}" --batch_size "${PREP_BATCH}" || die "학습 latent (cogvideox prep) 실패"
# ①b vjs_rw 가중치: 학습 clip (원 OpenVid 영상) 의 정확 VJS → w = n·softmax(z/β) (lora_train/rw_weights.py; 측정은 video 단위 resume)
if [[ " ${ARMS[*]} " == *" vjs_rw "* ]]; then
  stage rw_list "${PYC[@]}" -m utils_local.lora_train.rw_weights list --data "${DATA}" --clips "${CLIPS_CSV}" --group "${RW_GROUP}" \
      --out "${RW_DIR}/list.csv" || die "rw 학습 clip 목록 실패"
  stage rw_vjs gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${RW_JT}" --stride "${RW_S}" --train_T "${T}" --window "${RW_WIN}" \
      --batch_size "${RW_JBATCH}" --data_root "${ROOT}" --list "${RW_DIR}/list.csv" --save_emb 0 --out "${RW_DIR}/vjs" || die "rw 학습 clip 정확 VJS 실패"
  stage rw_weights "${PYC[@]}" -m utils_local.lora_train.rw_weights weights --list "${RW_DIR}/list.csv" --scores "${RW_DIR}/vjs/scores.jsonl" \
      --mode score --beta "${RW_BETA}" --sign "${RW_SIGN}" --out "${RW_W}" || die "rw 가중치 실패"
fi
# ② arm 마다 LoRA (resume.pt 에서 이어 함). LoRA hp = 읽기 쉬운 앞부분 + 학습 설정 전체의 sha256 앞 8 (ckpt 자리 규칙 그대로).
#    workdir method 폴더의 record/train/train_settings.txt 에 lora_dir 이 있고 경로 값만 다르면 (자리를 옮겨 hash 가 바뀐 경우) 그 옛 LoRA 를 씀 (wd_lora_reuse).
HP_COMMON="r${RANK}_a${ALPHA}_lr${LR}_bs${BATCH}_steps${STEPS}_wu${WARMUP}_clips${NCLIP}_${H}x${W}x${T}"
TRAIN_TXT="$(printf '%s\n' "backbone=cogvideox" "base=${BASE}" "data=${DATA}" "clips_csv=$(fsha "${CLIPS_CSV}")" "clips=${NCLIP}" "res=${H}x${W}x${T}" \
  "steps=${STEPS}" "batch=${BATCH}" "rank=${RANK}" "alpha=${ALPHA}" "lr=${LR}" "seed=${SEED}" "optim=videorepa warmup ${WARMUP} beta2 ${BETA2}")"
declare -A LD=() HP=()
for arm in "${ARMS[@]}"; do
  l="$(loss_of "${arm}")"; X=()
  case "${l}" in
    repa) X=(--teacher_cache "${TEACH_CACHE}" --repa_teacher VideoMAEv2 --repa_teacher_ckpt "${TEACH}" --repa_layer "${REPA_LAYER}" --repa_ds "${REPA_DS}"
             --repa_margin "${REPA_MARGIN}" --lambda_mode fixed --lambda0 "${REPA_COEF}" --clip_root "${ROOT}" --vjepa "${JM}")
          XT="repa=VideoMAEv2 $(fsha "${TEACH}") L${REPA_LAYER} ds${REPA_DS} c${REPA_COEF} m${REPA_MARGIN}";;
    aprx_vjs_loss) X=(--vjepa "${JM}" --k "${VJS_K}" --p "${VJS_P}" --q "${VJS_Q}" --sign "${VJS_SIGN}" --jepa_T "${VJS_JT}" --jepa_stride "${VJS_JS}"
             --offload_transformer "${OFFLOAD}" --lambda_mode "${VJS_LMODE}" --lambda0 "${VJS_L0}")
          XT="vjs=${VJS_LMODE} ${VJS_L0} k${VJS_K} p${VJS_P} q${VJS_Q} s${VJS_SIGN} jT${VJS_JT} js${VJS_JS} off${OFFLOAD} vjepa=${JM}";;
    vjs_rw) X=(--rw_weights "${RW_W}")
          XT="rw=$(fsha "${RW_W}") b${RW_BETA} s${RW_SIGN} g${RW_GROUP} T${RW_JT} trainT${T}s${RW_S} ${RW_WIN} vjepa=${JM}";;
    base) XT="";;
  esac
  TXT="$(printf '%s\n' "loss=${l}" "${TRAIN_TXT}" "${XT}")"
  HP[${arm}]="${HP_COMMON}_t$(printf '%s\n' "${TXT}" | sha256sum | cut -c1-8)"
  if [[ "${l}" == repa ]]; then NEW_LD="${ROOT}/ckpt/lora_ckpt/baselines/videorepa/${BASE_NAME}/${TODO_ID}/${HP[${arm}]}/seed=${SEED}"
  else NEW_LD="${ROOT}/ckpt/lora_ckpt/ours/${BASE_NAME}/${l}/${TODO_ID}/${HP[${arm}]}/seed=${SEED}"; fi
  check_train_settings "${A_TREC[${arm}]}" "${TXT}"
  LD[${arm}]="$(wd_lora_reuse "${MD[${arm}]}" "${NEW_LD}" "${TXT}")"
  [[ "${LD[${arm}]}" != "${NEW_LD}" ]] && echo "[${TODO_ID}] ${arm}: 옛 LoRA 폴더를 씀 (record/train/train_settings.txt, 경로 값만 다름): ${LD[${arm}]#"${ROOT}"/}" | tee -a "${LOG}"
  # LoRA 의 입력 식별자 (train.py conf ident.data.path = latent 폴더 절대 경로) 가 지금 DATA 와 다르면 train.py 가 멈춤 → 미리 알림
  for j in "${LD[${arm}]}/pytorch_lora_weights.safetensors.json" "${LD[${arm}]}/conf.json"; do
    if [[ -f "${j}" ]] && ! grep -qF "\"${DATA}\"" "${j}"; then
      echo "[${TODO_ID}] 경고: ${j#"${ROOT}"/} 의 학습 data 경로가 지금 DATA (${DATA#"${ROOT}"/}) 와 다름 → train.py 가 '다른 설정' 으로 멈춤. 옛 latent 폴더를 B16_DATA_DIR=… 로 주거나 owner 결정 (workdir 옮김 261118)" | tee -a "${LOG}" >&2
      break
    fi
  done
  stage "train_${arm}" gpu "${PYE[@]}" -m utils_local.lora_train.train --backbone cogvideox --loss "${l}" --ckpt "${BASE}" --data "${DATA}" --out "${LD[${arm}]}" \
      --steps "${STEPS}" --batch_size "${BATCH}" --lr "${LR}" --rank "${RANK}" --lora_alpha "${ALPHA}" --seed "${SEED}" \
      --cog_optim videorepa --warmup_steps "${WARMUP}" --cog_beta2 "${BETA2}" --stop_after "${B16_STOP_AFTER:-0}" --log_dir "${A_TREC[${arm}]}" "${X[@]}" \
      || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
  if [[ "${DRY_RUN}" != 1 && ! -f "${LD[${arm}]}/pytorch_lora_weights.safetensors" ]]; then
    finish "중단" "${arm} 학습이 step $(tail -1 "${A_TREC[${arm}]}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B16_STOP_AFTER; 같은 명령으로 이어서)"; exit 130
  fi
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "${A_TEV[${arm}]}"
    { printf '%s\n' "${TXT}"; echo "lora_dir=${LD[${arm}]}"; } > "${A_TREC[${arm}]}/train_settings.txt.tmp" && mv "${A_TREC[${arm}]}/train_settings.txt.tmp" "${A_TREC[${arm}]}/train_settings.txt"
  fi
  run "${PYC[@]}" -m utils_local.jepa_reward.plot_loss --log "${A_TREC[${arm}]}/train_log.csv" --arm "${arm}" --copy_to "${A_TEV[${arm}]}" || echo "[${TODO_ID}] ${arm} loss 곡선 건너뜀"
done
# ③ 생성 (VideoREPA 공식 inference, 끝난 mp4 건너뜀) → results/<setting>/, gen_conf·timing·captions → record/<setting>/ (+ <ID>_gen_cond.txt)
for arm in "${ARMS[@]}"; do
  put_cond "${A_REC[${arm}]}/${TODO_ID}_gen_cond.txt" "$(printf '%s\n' "${COND_TXT}" "lora_dir=${LD[${arm}]}")"
  stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.vrepa_gen gen --model_path "${BASE}" --lora_path "${LD[${arm}]}" --lora_alpha "${ALPHA}" --lora_rank "${RANK}" \
      "${GEN_ARGS[@]}" --out_videos "${A_RES[${arm}]}" --record_dir "${A_REC[${arm}]}" || die "${arm} 생성 실패 (같은 명령으로 이어서)"
done
# ④ VideoPhy (+ VideoPhy-2): B15 와 같은 덩어리 방식 (VP_CHUNK video 씩, 끝난 덩어리 건너뜀). eval 은 bench 마다 다른 폴더, record 는 같은 record/<setting>/videophy
vp() {   # vp <arm>
  local n=0 lims=() k b ck ed cap="${A_REC[$1]}/captions.csv"
  [[ "${DRY_RUN}" == 1 ]] || n=$(( $(wc -l < "${cap}") - 1 ))
  if (( VP_CHUNK > 0 && n > VP_CHUNK )); then for ((k = VP_CHUNK; k < n; k += VP_CHUNK)); do lims+=("${k}"); done; fi
  lims+=(0)
  for b in videophy videophy2; do
    [[ "${b}" == videophy2 && "${VP2}" != 1 ]] && continue
    ck="${VP1}"; ed="${A_EVP[$1]}"; [[ "${b}" == videophy2 ]] && { ck="${VP2C}"; ed="${A_EVP2[$1]}"; }
    for k in "${lims[@]}"; do
      stage "${b}_$1_l${k}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "${b}" --videos "${A_RES[$1]}" --captions "${cap}" --ckpt "${ck}" \
          --eval_dir "${ed}" --record_dir "${A_REC[$1]}/videophy" --batch_size "${VP_BATCH}" --limit "${k}" || die "$1 ${b} 실패"
    done
  done
}
for arm in "${ARMS[@]}"; do
  vp "${arm}"
  run stage_inputs "${arm}" "${arm}" || die "${arm} 표 입력 사본 실패"
  run "${PYC[@]}" -m utils_local.physbench.b16_online eval_check --eval_dir "${INPUTS}/${arm}" --record_dir "${A_REC[${arm}]}/videophy" \
      --videos "${A_RES[${arm}]}" --captions "${A_REC[${arm}]}/captions.csv" --vp1 "${VP1}" --vp2 "$([[ "${VP2}" == 1 ]] && echo "${VP2C}")" --prompts "${EP_CHECK}" --seed "${EVAL_SEED}" \
      || die "${arm} 평가 결과가 완전하지 않음"
done
if [[ "${B16_SKIP_TABLE}" == 1 ]]; then
  [[ "${DRY_RUN}" == 1 ]] && { finish x x; echo "[Done] ${TODO_ID} (${MODE}) DRY_RUN (표 없음)"; exit 0; }
  finish "완료 (표 없음)" "$(IFS=,; echo "${ARMS[*]}") 학습·생성·평가 끝 (setting ${SETTING}); 비교 표 = make_full_table_cogvideox.sh"; exit 0
fi
# ⑤ 표 (B15 행 + 학습 arm) · 판정 · 학습 loss 요약 → 표 폴더 (B16_arms.txt = 어느 method 폴더·LoRA 의 행인지; TAG 는 판정 json 에)
TAG="${HP_COMMON}_seed${SEED}_h$(printf '%s\n' "${ARMS[@]}" "${HP[@]}" | sha256sum | cut -c1-8)"
TD="${TABLE_DIR}"
TA=(); TL=()
for kv in "${REUSE[@]}"; do TA+=(--arm "${kv%%=*}=${INPUTS}/$(in_name "${kv#*=}")"); done
for arm in "${ARMS[@]}"; do
  TA+=(--arm "${arm}=${INPUTS}/${arm}")
  TL+=(--arm "${arm}=${INPUTS}/${arm}/train_log.csv")
done
if [[ "${DRY_RUN}" != 1 ]]; then
  { echo "tag=${TAG}"; for k in "${REUSE[@]#*=}" "${ARMS[@]}"; do echo "${k}	${MD[${k}]#"${ROOT}"/}	${LD[${k}]:-}"; done; } > "${TD}/${TODO_ID}_arms.txt.tmp" \
    && mv "${TD}/${TODO_ID}_arms.txt.tmp" "${TD}/${TODO_ID}_arms.txt" || die "B16_arms.txt 쓰기 실패"
fi
stage table "${PYC[@]}" -m utils_local.physbench.vrepa_table "${TA[@]}" --out "${TD}/${TODO_ID}_table" || die "표 실패"
stage train_loss "${PYC[@]}" -m utils_local.physbench.b16_online train_summary "${TL[@]}" --out "${TD}/${TODO_ID}_train_loss" || die "학습 loss 요약 실패"
stage verdict "${PYC[@]}" -m utils_local.physbench.b16_verdict "${TD}/${TODO_ID}_table.csv" "videorepa,videorepa_released" "${TD}/${TODO_ID}_diff.json" || die "판정 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x x; echo "[Done] ${TODO_ID} (${MODE}) DRY_RUN"; exit 0; }
v="$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" "${TD}/${TODO_ID}_diff.json")" || die "판정 json 읽기 실패"
finish "${v}" "$(tail -n +2 "${TD}/${TODO_ID}_table.csv" | tr '\n' ';') | 표·차이·학습 loss ${TD#"${ROOT}"/}/"
echo "[Done] ${TODO_ID} (${MODE}) → ${RES_JSON#"${ROOT}"/}"
