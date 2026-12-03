#!/bin/bash
# B9 몸통 (online·offline 공통): LoRA loss 비교. vjs_loss_beats_videorepa.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION 을 정하고 source. 값 (B9_*) 은 _cfg.sh.
#   arm (B9_ARMS): baseline (학습 없음) · base (flow matching 만) · videorepa (VideoREPA TRD, baseline 방법 재학습) · aprx_vjs_loss (L_base + λ·(−근사 VJS))
#     · vjs_rw (B3 꼴 reward 가중 FM: w = n·softmax(z/β), z = 학습 clip 의 정확 VJS 를 그룹 안 표준화) · vjs_rw_contrastive (B4 꼴: r = VJS − VJS(shuffle))
#     · vjs_draft (B3b 꼴 −S_k 만, L_base 계수 0)
#   ① 학습 clip latent (jepa_reward/aux_data.py; B3c 와 같은 clip 목록·폴더) ①b vjs_rw* 가 있으면 학습 clip (실제 OpenVid) 의 정확 VJS
#      (window start = aux_data 가 쓰는 앞 frame; contrastive 는 + time-shuffle) → record/rw/weights_{score,contrastive}.csv (lora_train/rw_weights.py)
#   ② arm 마다 LoRA (lora_train/train.py --loss; 같은 clip 순서·noise·σ·seed·초기값)
#   ③ 같은 평가 prompt (VideoPhy prompt) · 같은 seed 로 생성 ④ B8 VideoPhy SA·PC (+ VideoPhy-2) ⑤ 정확 VJS ⑥ b5 지표 (u_mag 등)
#   ⑦ arm 표 (b9_table: videorepa·base·baseline 대비 짝 검정 + u_mag 보정 줄)
#   판정 (b9_table verdict, 정의는 b9_table.DEFINITION): 기준 arm = videorepa (사용자 규칙 2026-11-17), VJS loss arm 중 하나라도 이기면 예.
#     VideoPhy SA·PC 짝 검정·판정 = video 별 원점수 (0–1) 짝 차이, 요약 = 원점수 평균 + ≥0.5 비율. − base·− baseline 은 2 차 줄.
#   폴더 (workdir 규칙 2026-11-18, shells/others/_paths.sh · _lora_loss_arms_dirs.sh): arm 마다 method 폴더 M = workdir/<바탕>/<method>/res=…/…/seed=S (baseline = workdir/<바탕>/baseline)
#     M/results/<prompt_name>/v<prompt 글 hash>_s<seed>.mp4 (최종 영상은 여기에만: gen --videos_dir; record 의 gen/ 은 list.csv·latent·log), M/eval/physical_aware/{videophy,videophy2}/<setting>/ (videophy*.json·per_video.csv),
#     M/eval/physical_aware/pgml_metrics/<setting>/pgml_<CLIP>_h<8>/metrics.jsonl, M/eval/train/ (loss 곡선),
#     M/record/<setting>/{gen/, captions.csv, videophy/ (점수·지문), vjs/, gen_cond.txt}, M/record/train/{train_log.csv, conf.json, train_settings.txt (lora_dir)}
#     <setting> = <prompt 묶음>_seed<S>[x<n>]_<GEN HxWxT> (예 vpfirst8_seed1000x2_256x448x17, vp344_seed42_480x832x97)
#     학습 clip 정확 VJS (vjs_rw*) = workdir/<바탕>/_data/physical_aware/rw/res<HxWxT>_clips<n>_jT<T>_js<s>/
#     표 = workdir/<바탕>/_tables/physical_aware/videophy/<setting>/B9/<tag>/{B9_table.*, B9_pairs.csv, record/{cond.txt, stage_times.csv}}
#       (tag 기본 clips<n>_steps<s>_seed<S>; cond.txt = 출력을 바꾸는 설정 전부, 다르면 섞지 않고 멈춤 → B9_TABLE_TAG 로 다른 표)
#     판정 workdir/<바탕>/_runs/physical_aware/B9/eval/B9.json, log …/B9/record/log/B9.log
#     code 판 지문 (옛 <cond>_h·<hp>_t hash) 은 폴더 이름에 없음: record/<setting>/gen_cond.txt · record/train/train_settings.txt · 표 record/cond.txt
#   LoRA (ckpt 경로 규칙): 우리 = ckpt/lora_ckpt/ours/<바탕>/<loss>/B9/<hp>/seed=S/, VideoREPA = ckpt/lora_ckpt/baselines/videorepa/<바탕>/B9/<hp>/seed=S/
#   학습 latent: method 마다 workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<prefix>_<H>x<W>_T=<T>_<method>/ (wd_latent_dir);
#     auto 규모 (scale_prepare) 는 공용 캐시 하나를 읽기만 (aux_data 건너뜀)
#   이어 하기: 단계마다 python 이 끝난 단위 (step·video) 를 건너뜀 → 같은 명령. B9_STOP_AFTER=n = 학습 n step 뒤 멈춤 (resume 시험).
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
source "${ROOT}/shells/others/_paths.sh"
# TODO_RUN_ID (method 별 front-end, shells/*/exp_main/_rows/{baselines,ours}/<method>_wan.sh): 실행 단위 폴더 이름 (기본 TODO_ID)
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_RUN_ID:-${TODO_ID}}")" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
[[ -z "${B9_COND:-}" ]] || die "B9_COND 는 더 이상 쓰지 않음 (2026-11-18 workdir 규칙: arm 마다 method 폴더, 표는 B9_TABLE_TAG)" 2
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
BB_ARG=(); [[ "${WAN_BACKBONE:-wan}" == wan ]] || BB_ARG=(--backbone "${WAN_BACKBONE}")   # 바탕 모델 backend (기본 wan = Wan2.2, 인자 없음)
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${B9_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B9_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
TEACH="${B9_REPA_TEACHER_CKPT:-}"
[[ -z "${TEACH}" && "${B9_REPA_TEACHER}" == VideoMAEv2 ]] && TEACH="${ORI_DIR}/ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth"
[[ -z "${TEACH}" ]] && TEACH="${JM}"
read -r -a ARMS <<< "${B9_ARMS//,/ }"
NEED=("${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}")
[[ " ${ARMS[*]} " == *" videorepa "* ]] && NEED+=("${TEACH}")          # teacher 는 videorepa arm 이 있을 때만
for f in "${NEED[@]}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${f}" 3
done
[[ "${B9_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B9_VP2=0 으로 빼기)" 3
BASE_MODEL="$(basename "${WAN}")"
EP="${B9_EVAL_PROMPTS:-$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt}"
CLIPS="${B9_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
# 학습 latent 캐시 (2026-11-19 owner: method 마다 따로) = wd_latent_dir <바탕> <prefix>_<H>x<W>_T=<T>_<학습 arm 의 method 폴더 이름 (+ 로 이음)>
#   → workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<이름> (같은 이름의 옛 datasets/physical_aware/aux_latents/<이름>/manifest.json 이 있으면 그것).
#   method 끼리 manifest (마지막 aux_data 의 clip 목록) 를 서로 덮어쓰지 않게. WAN_DATA_DIR 로 바꿀 수 있음.
#   WAN_DATA_DIR = TRAIN_DATA_SHARED (_train_scale.sh scale_prepare 의 64k clip 공용 캐시) 이면 읽기만: aux_data 를 돌리지 않음 (DATA_RO=1).
loss_of() { case "$1" in baseline) echo "";; videorepa) echo repa;; *) echo "$1";; esac; }
data_tag() { local a; for a in "${ARMS[@]}"; do [[ -n "$(loss_of "${a}")" ]] && wd_method "${a}"; done | sort -u | paste -sd+; }
DATA="${WAN_DATA_DIR:-$(wd_latent_dir "${BASE_MODEL}" "${WAN_DATA_PREFIX:-wan22}_${B9_H}x${B9_W}_T=${B9_T}_$(data_tag)")}" || die "학습 latent 폴더 조립 실패" 2
DATA_RO=0; [[ -n "${TRAIN_DATA_SHARED:-}" && "${DATA}" == "${TRAIN_DATA_SHARED}" ]] && DATA_RO=1
NEV="${B9_EVAL_LIMIT/#0/all}"
source "$(dirname "${BASH_SOURCE[0]}")/_lora_loss_arms_dirs.sh"     # B9_CKPT·NCLIP·SETTING·B9_TAG·B9_RW_NAME, b9_mdir <arm>
[[ "${B9_CKPT}" == "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" ]] || die "바탕 ckpt 이름 ${B9_CKPT} ≠ 실행 단위 폴더 이름" 2
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# 출력을 바꾸는 설정 전부 (arm 목록·batch 크기 중 결과 무관한 것·STOP_AFTER·OFFLOAD 는 뺌). 같은 값이면 같은 폴더 (resume).
COND_KEYS="GEN_H GEN_W GEN_T NFE GEN_BATCH EVAL_LIMIT EVAL_SEEDS EVAL_SEED0 H W T CLIPS STEPS BATCH RANK LR SEED VJS_LAMBDA_MODE VJS_LAMBDA0 VJS_K VJS_P
  VJS_Q VJS_SIGN VJS_JT VJS_JSTRIDE RW_BETA RW_SIGN RW_GROUP REPA_TEACHER REPA_LAYER REPA_DS REPA_COEF REPA_MARGIN JT JSTRIDE VP2"
COND_TXT="$(for k in ${COND_KEYS}; do v="B9_${k}"; echo "${k}=${!v}"; done
  echo "eval_prompts=$(fsha "${EP}")"; echo "clips_csv=$(fsha "${CLIPS}")"
  echo "wan=${WAN}"; echo "vjepa=${JM}"; echo "videophy=${VP1}"; echo "videophy2=${VP2}"; echo "teacher=${TEACH}")"
# 표 폴더 (setting·tag) 의 record/cond.txt = 위 설정 전부: 이미 있는데 다르면 섞지 않고 멈춤 (다른 설정이면 B9_TABLE_TAG 로 다른 표)
TABLE_DIR="$(wd_table "${B9_CKPT}" videophy "${SETTING}" "${TODO_ID}" "${B9_TAG}")" || die "표 폴더 이름 실패 (B9_TABLE_TAG)" 2
TREC="${TABLE_DIR}/record"
# B9_SKIP_TABLE=1 (front-end 가 arm 하나만): 표·표 cond 를 건드리지 않음 (표는 make_table_<model>.sh), stage 시간은 실행 단위 폴더에
if [[ "${B9_SKIP_TABLE:-0}" != 1 && -f "${TREC}/cond.txt" && "$(< "${TREC}/cond.txt")" != "${COND_TXT}" ]]; then
  die "${TREC}/cond.txt 가 지금 설정과 다름 (섞지 않음; 다른 설정이면 B9_TABLE_TAG=…): $(diff <(printf '%s\n' "${COND_TXT}") "${TREC}/cond.txt" | head -5 | tr '\n' ' ')" 2
fi
declare -A MD
for arm in "${ARMS[@]}"; do MD[${arm}]="$(b9_mdir "${arm}")" || die "arm ${arm} 의 method 폴더 실패" 2; done
JC="T=${B9_JT}_stride=${B9_JSTRIDE}"
# PGML 식 지표 (b5_metrics) 의 CLIP model 은 <cond> hash 가 아니라 지표 파일 이름의 hash 로 (2026-11-17 parent 지시: EvalCrafter CLIP ViT-B/32 로 바꿈):
#   eval/<arm>/pgml_<clip 이름>_h<8>/metrics.jsonl (h = CLIP model 경로·이름의 sha256 앞 8) → CLIP 만 바꾸면 b5_metrics·표만 다시, 학습·생성·VideoPhy·VJS 는 resume 로 건너뜀.
#   B9_SKIP_METRICS=1 = b5 지표·표 단계를 건너뜀 (CLIP 가중치를 기다릴 때).
CLIP_TAG="$(basename "${B9_CLIP_MODEL}" | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_' | cut -c1-40)_h$(printf '%s' "${B9_CLIP_MODEL}" | sha256sum | cut -c1-8)"
MET_NAME="pgml_${CLIP_TAG}/metrics.jsonl"   # 폴더 = b5_metrics condition.json 이 CLIP 마다 따로
RW_DIR="$(wd_data "${B9_CKPT}" rw "${B9_RW_NAME}")" || die "rw 폴더 이름 실패" 2   # vjs_rw* 가중치 (학습 clip 정확 VJS → weights_<mode>.csv; 측정은 video 단위 resume)
rw_csv() { local t="b${B9_RW_BETA}_s${B9_RW_SIGN}_g${B9_RW_GROUP}"; case "$1" in vjs_rw) echo "${RW_DIR}/weights_score_${t}.csv";; vjs_rw_contrastive) echo "${RW_DIR}/weights_contrastive_${t}.csv";; esac; }   # 설정마다 다른 파일 (같은 측정 캐시를 나눠 쓰는 설정끼리 덮어쓰지 않음)
# arm → loss (registry 이름) / LoRA 폴더 (한 곳에서 조립: ckpt/lora_ckpt/{ours/<바탕>/<loss>, baselines/videorepa/<바탕>}/B9/<hp>/seed=S)
#   <hp> = 읽기 쉬운 앞부분 + _t<8> = 그 loss 의 학습 설정·입력 전부 (공통: H·W·T·clip 수·steps·batch·rank·lr, 학습 clip csv sha256,
#   Wan 경로, latent 폴더; loss 별: λ·k·p·q·sign·jepa 창·V-JEPA 경로·loss code 판 / REPA teacher·경로·layer·ds·coef·margin / rw 가중치 sha256)
#   의 sha256 앞 8자 (Codex r2: p·q·sign·입력이 다른 실험이 같은 LoRA 폴더에 섞이지 않게). seed 는 폴더 seed=S.
HP_COMMON="r${B9_RANK}_lr${B9_LR}_bs${B9_BATCH}_steps${B9_STEPS}_clips${NCLIP}_${B9_H}x${B9_W}x${B9_T}"
train_txt() {
  local l; l="$(loss_of "$1")"
  printf '%s\n' "loss=${l}" "H=${B9_H}" "W=${B9_W}" "T=${B9_T}" "clips=${B9_CLIPS}" "steps=${B9_STEPS}" "batch=${B9_BATCH}" "rank=${B9_RANK}" \
    "lr=${B9_LR}" "clips_csv=$(fsha "${CLIPS}")" "wan=${WAN}" "data=${DATA}"
  case "${l}" in
    repa) printf '%s\n' "teacher=${B9_REPA_TEACHER}" "teacher_ckpt=${TEACH}" "layer=${B9_REPA_LAYER}" "ds=${B9_REPA_DS}" "coef=${B9_REPA_COEF}" \
            "margin=${B9_REPA_MARGIN}" "rope=patch_grid_hw v1";;
    aprx_vjs_loss|vjs_draft) printf '%s\n' "lambda_mode=${B9_VJS_LAMBDA_MODE}" "lambda0=${B9_VJS_LAMBDA0}" "k=${B9_VJS_K}" "p=${B9_VJS_P}" "q=${B9_VJS_Q}" \
            "sign=${B9_VJS_SIGN}" "jT=${B9_VJS_JT}" "jstride=${B9_VJS_JSTRIDE}" "vjepa=${JM}" "clamp_grad=decoder" "frame_repeat=sum";;
    vjs_rw|vjs_rw_contrastive) printf '%s\n' "rw_weights=$(fsha "$(rw_csv "${l}")")" "beta=${B9_RW_BETA}" "rw_sign=${B9_RW_SIGN}" "group=${B9_RW_GROUP}" \
            "rw_vjs=window start T ${B9_JT} stride ${B9_JSTRIDE}" "vjepa=${JM}";;
  esac
}
hp_of() {
  local h; h="$(train_txt "$1" | sha256sum | cut -c1-8)"
  case "$(loss_of "$1")" in
    repa) echo "${HP_COMMON}_${B9_REPA_TEACHER}_L${B9_REPA_LAYER}_ds${B9_REPA_DS}_c${B9_REPA_COEF}_m${B9_REPA_MARGIN}_t${h}";;
    aprx_vjs_loss) echo "${HP_COMMON}_lam${B9_VJS_LAMBDA_MODE}${B9_VJS_LAMBDA0}_k${B9_VJS_K}_jT${B9_VJS_JT}s${B9_VJS_JSTRIDE}_t${h}";;
    vjs_draft) echo "${HP_COMMON}_k${B9_VJS_K}_jT${B9_VJS_JT}s${B9_VJS_JSTRIDE}_t${h}";;
    vjs_rw|vjs_rw_contrastive) echo "${HP_COMMON}_b${B9_RW_BETA}_s${B9_RW_SIGN}_g${B9_RW_GROUP}_jT${B9_JT}s${B9_JSTRIDE}_t${h}";;
    *) echo "${HP_COMMON}_t${h}";;
  esac
}
lora_dir() {
  local l; l="$(loss_of "$1")"
  if [[ "${l}" == repa ]]; then echo "${ORI_DIR}/ckpt/lora_ckpt/baselines/videorepa/${BASE_MODEL}/B9/$(hp_of "$1")/seed=${B9_SEED}"
  else echo "${ORI_DIR}/ckpt/lora_ckpt/ours/${BASE_MODEL}/${l}/B9/$(hp_of "$1")/seed=${B9_SEED}"; fi
}
echo "[B9] (${MODE}) arms=${ARMS[*]} | train ${NCLIP} clip ${B9_H}×${B9_W}×${B9_T} steps=${B9_STEPS} batch=${B9_BATCH} rank=${B9_RANK} lr=${B9_LR} seed=${B9_SEED} \
| VJS λ ${B9_VJS_LAMBDA_MODE} ${B9_VJS_LAMBDA0} k=${B9_VJS_K} | REPA ${B9_REPA_TEACHER} L${B9_REPA_LAYER} ds${B9_REPA_DS} c=${B9_REPA_COEF} m=${B9_REPA_MARGIN} \
| eval ${NEV}×${B9_EVAL_SEEDS} (seed0 ${B9_EVAL_SEED0}) ${B9_GEN_H}×${B9_GEN_W}×${B9_GEN_T} nfe=${B9_NFE} | VJS T=${B9_JT} stride=${B9_JSTRIDE} | VideoPhy-2 ${B9_VP2} | CLIP ${B9_CLIP_MODEL} (${MET_NAME}) \
| setting ${SETTING} | 표 ${TABLE_DIR#"${ROOT}"/}" | tee -a "${LOG}"
for arm in "${ARMS[@]}"; do echo "[B9]   ${arm} → ${MD[${arm}]#"${ROOT}"/}" | tee -a "${LOG}"; done
# method 폴더의 record/train/train_settings.txt 가 지금 학습 설정과 다르면 (workdir 안 경로 값은 빼고 비교) 쓰기 전에 멈춤: 폴더 이름에 없는 값 (p·q·sign 등) 이 달라도 섞지 않음 (Codex r1)
#   check_train_settings early = 시작할 때 (rw 가중치가 아직 없을 수 있어 rw_weights 줄은 뺌), full = rw 가중치를 만든 뒤 학습 직전. DRY_RUN 은 경고만.
check_train_settings() {
  local phase="$1" arm f have want
  for arm in "${ARMS[@]}"; do
    [[ -n "$(loss_of "${arm}")" ]] || continue
    f="$(wd_train_record "${MD[${arm}]}")/train_settings.txt"; [[ -f "${f}" ]] || continue
    have="$(wd_norm_settings < "${f}")"; want="$(train_txt "${arm}" | wd_norm_settings)"
    if [[ "${phase}" == early ]]; then have="$(sed '/^rw_weights=/d' <<< "${have}")"; want="$(sed '/^rw_weights=/d' <<< "${want}")"; fi
    [[ "${have}" == "${want}" ]] && continue
    local msg="${arm}: ${f#"${ROOT}"/} 가 지금 학습 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "${want}") <(printf '%s\n' "${have}") | grep '^[<>]' | head -4 | tr '\n' ' ')"
    if [[ "${DRY_RUN}" == 1 ]]; then echo "[B9] DRY_RUN 경고: ${msg}" >&2; else die "${msg}" 2; fi
  done
}
check_train_settings early
gpu() {   # GPU 단계: 남의 process 에 양보 (online; offline 서버는 혼자 씀) → lock → 명령
  # YIELD_GPU=0 을 명시하면 양보 생략 (A6000 다중 GPU: gpu_yield 는 서버 전체 process 를 보므로 남의 GPU 가 늘 차 있으면 끝없이 기다림; 2026-11-27 사용자 지시). 비어 있으면 예전처럼 양보.
  if [[ "${DRY_RUN}" != 1 && "${FRONT_MODE:-${MODE:-online}}" != offline && "${YIELD_GPU-}" != 0 ]]; then source "$(wd_shell check/gpu_yield.sh)" && gpu_yield || return 1; fi
  if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi
}
export PYTHONDONTWRITEBYTECODE=1
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
ST="${TREC}/stage_times.csv"; [[ "${B9_SKIP_TABLE:-0}" == 1 ]] && ST="${TODO_RUN_DIR}/record/stage_times.csv"
if [[ "${DRY_RUN}" == 1 ]]; then :
elif [[ "${B9_SKIP_TABLE:-0}" == 1 ]]; then mkdir -p "$(dirname "${ST}")"
else
  mkdir -p "${TREC}"
  printf '%s\n' "${COND_TXT}" > "${TREC}/cond.txt.tmp" && mv "${TREC}/cond.txt.tmp" "${TREC}/cond.txt"
fi
# arm 의 생성·평가 조건 (path 와 무관한 LoRA 이름) → <M>/record/<setting>/gen_cond.txt: 이미 있는데 다르면 섞지 않고 멈춤
gen_cond_txt() {   # gen_cond_txt <arm> <LoRA 폴더 또는 빈 값>
  printf '%s\n' "arm=$1" "gen=jepa_reward.gen ${B9_GEN_H}x${B9_GEN_W}x${B9_GEN_T} nfe ${B9_NFE} batch ${B9_GEN_BATCH}" \
    "prompts=$(fsha "${EP}") limit ${B9_EVAL_LIMIT:-0}" "seeds=${B9_EVAL_SEED0} n ${B9_EVAL_SEEDS}" "wan=${WAN}" \
    "lora=${2:+${2#"${ORI_DIR}/ckpt/lora_ckpt/"}}" "vjs=center T ${B9_JT} stride ${B9_JSTRIDE} vjepa ${JM}" "videophy=${VP1}" "videophy2=${VP2} on ${B9_VP2}"
}
guard_txt() {   # guard_txt <파일> <글>: 있는데 다르면 멈춤, 없으면 tmp → rename 으로 씀
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then die "$1 이 지금 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "$2") "$1" | head -5 | tr '\n' ' ')" 2; fi
  [[ "${DRY_RUN}" == 1 || -f "$1" ]] && return 0
  mkdir -p "$(dirname "$1")" && printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1" || die "$1 쓰기 실패"
}
stage() {   # stage <이름> <명령…>: wall 시간을 record/stage_times.csv 에. rc 75 (GPU 양보) 는 '중단'
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  return ${rc}
}
# 2. [Run]
NEED_TRAIN=0; for arm in "${ARMS[@]}"; do [[ -n "$(loss_of "${arm}")" ]] && NEED_TRAIN=1; done   # baseline 만 돌 때는 학습 latent 가 필요 없음 (Codex r1)
if [[ "${NEED_TRAIN}" == 1 && "${DATA_RO}" == 1 ]]; then   # 공용 캐시 (scale_prepare 가 만듦): 읽기만, manifest 를 다시 쓰지 않음
  [[ "${DRY_RUN}" == 1 || -f "${DATA}/manifest.json" ]] || die "공용 학습 latent 가 없음: ${DATA}/manifest.json (scale_prepare 가 먼저 만들어야 함)" 3
  echo "[B9] 학습 latent = 공용 캐시 (읽기만, aux_data 건너뜀): ${DATA}" | tee -a "${LOG}"
elif [[ "${NEED_TRAIN}" == 1 ]]; then
  stage aux_data gpu "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" "${BB_ARG[@]}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
      --limit "${B9_CLIPS}" --H "${B9_H}" --W "${B9_W}" --T "${B9_T}" || die "학습 clip latent 실패"
fi
# ①b vjs_rw* 가중치: 학습 clip (실제 OpenVid) 의 정확 VJS. 학습 latent 가 실제 clip 이므로 생성 video 가 아니라 그 clip 자체를 잼 (VJS 가중 flow matching).
#    window start · T B9_JT · stride B9_JSTRIDE = aux_data 가 쓰는 앞 B9_T frame 안. 그룹 B9_RW_GROUP (all = 학습 clip 전체; caption 은 clip 마다 달라 w=1)
if [[ " ${ARMS[*]} " == *" vjs_rw "* || " ${ARMS[*]} " == *" vjs_rw_contrastive "* ]]; then
  RWM=(gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B9_JT}" --stride "${B9_JSTRIDE}" --window start
       --batch_size "${B9_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${ROOT}" --list "${RW_DIR}/list.csv" --save_emb 0)
  if [[ "${B9_RW_READY:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then   # 앞 단계의 측정이 끝나 있어야 함 (여기서는 읽기만)
    for f in "${RW_DIR}/list.csv" "${RW_DIR}/vjs/scores.jsonl"; do [[ -s "${f}" ]] || die "학습 clip VJS 측정이 없음: ${f} (B9_RW_READY=0 으로 먼저 측정)" 3; done
    [[ " ${ARMS[*]} " == *" vjs_rw_contrastive "* && ! -s "${RW_DIR}/vjs_shuffle/scores.jsonl" ]] && die "학습 clip shuffle VJS 측정이 없음: ${RW_DIR}/vjs_shuffle/scores.jsonl" 3
  fi
  [[ "${B9_RW_READY:-0}" == 1 ]] || stage rw_list env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.lora_train.rw_weights list --data "${DATA}" --clips "${CLIPS}" --group "${B9_RW_GROUP}" \
      --out "${RW_DIR}/list.csv" || die "rw 학습 clip 목록 실패"
  rw_measure() {   # rw_measure <이름> <out> [인자…]: B9_RW_SHARDS="0 1 2 3" 이면 GPU 마다 나눠 재고 합침. B9_RW_READY=1 이면 이미 잰 것을 읽기만
    local nm="$1" out="$2"; shift 2
    [[ "${B9_RW_READY:-0}" == 1 ]] && return 0
    if [[ -z "${B9_RW_SHARDS:-}" || "${DRY_RUN}" == 1 ]]; then   # 앞서 GPU 여러 장으로 재다 끊겼어도 합본을 만듦
      stage "${nm}" "${RWM[@]}" "$@" --out "${out}" || return 1
      if [[ "${DRY_RUN}" != 1 ]] && compgen -G "${out}/scores_s*of*.jsonl" > /dev/null; then env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY}" -m utils_local.jepa_score.merge_scores --dir "${out}" --list "${RW_DIR}/list.csv"; fi
      return
    fi
    source "$(wd_shell common/physical_aware/_rw_shards.sh)" && rw_shards "${B9_RW_SHARDS}" "${out}" "${RW_DIR}/list.csv" "${PY}" "${RWM[@]:1}" "$@"
  }
  rw_measure rw_vjs "${RW_DIR}/vjs" || die "rw 학습 clip 정확 VJS 실패"
  if [[ " ${ARMS[*]} " == *" vjs_rw "* ]]; then
    stage rw_weights env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.lora_train.rw_weights weights --list "${RW_DIR}/list.csv" \
        --scores "${RW_DIR}/vjs/scores.jsonl" --mode score --beta "${B9_RW_BETA}" --sign "${B9_RW_SIGN}" --out "$(rw_csv vjs_rw)" || die "rw 가중치 실패"
  fi
  if [[ " ${ARMS[*]} " == *" vjs_rw_contrastive "* ]]; then
    rw_measure rw_vjs_shuffle "${RW_DIR}/vjs_shuffle" --transform shuffle || die "rw 학습 clip shuffle VJS 실패"
    stage rw_weights_c env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.lora_train.rw_weights weights --list "${RW_DIR}/list.csv" \
        --scores "${RW_DIR}/vjs/scores.jsonl" --scores_shuffle "${RW_DIR}/vjs_shuffle/scores.jsonl" --mode contrastive --beta "${B9_RW_BETA}" \
        --sign "${B9_RW_SIGN}" --out "$(rw_csv vjs_rw_contrastive)" || die "rw contrastive 가중치 실패"
  fi
fi
if [[ "${B9_RW_ONLY:-0}" == 1 ]]; then   # 학습 clip 의 VJS 측정까지만 (vjs_rw 를 표에 넣지 않아도 vjs_infonce* 가 이 측정을 씀)
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  finish "완료" null "학습 clip VJS 측정까지 끝 (B9_RW_ONLY=1)" "${ST}"; exit 0
fi
check_train_settings full
declare -A LDS
for arm in "${ARMS[@]}"; do
  l="$(loss_of "${arm}")"; [[ -z "${l}" ]] && continue
  LD="$(wd_lora_reuse "${MD[${arm}]}" "$(lora_dir "${arm}")" "$(train_txt "${arm}")")"; LDS[${arm}]="${LD}"
  TR="$(wd_train_record "${MD[${arm}]}")"
  X=()
  case "${l}" in
    repa) X=(--repa_teacher "${B9_REPA_TEACHER}" --repa_teacher_ckpt "${TEACH}" --repa_layer "${B9_REPA_LAYER}" --repa_ds "${B9_REPA_DS}"
             --repa_margin "${B9_REPA_MARGIN}" --lambda_mode fixed --lambda0 "${B9_REPA_COEF}" --clip_root "${ROOT}" --vjepa "${JM}");;
    aprx_vjs_loss|vjs_draft) X=(--vjepa "${JM}" --k "${B9_VJS_K}" --p "${B9_VJS_P}" --q "${B9_VJS_Q}" --sign "${B9_VJS_SIGN}" --jepa_T "${B9_VJS_JT}"
             --jepa_stride "${B9_VJS_JSTRIDE}" --offload_transformer "${B9_OFFLOAD}")
             [[ "${l}" == aprx_vjs_loss ]] && X+=(--lambda_mode "${B9_VJS_LAMBDA_MODE}" --lambda0 "${B9_VJS_LAMBDA0}");;
    vjs_rw|vjs_rw_contrastive) X=(--rw_weights "$(rw_csv "${l}")");;
  esac
  stage "train_${arm}" gpu "${PYE[@]}" -m utils_local.lora_train.train --loss "${l}" --ckpt "${WAN}" "${BB_ARG[@]}" --data "${DATA}" --expect_clips "${CLIPS}" --expect_n "${B9_CLIPS}" ${TRAIN_EXTRA:-} --out "${LD}" \
      --steps "${B9_STEPS}" --batch_size "${B9_BATCH}" --lr "${B9_LR}" --rank "${B9_RANK}" --seed "${B9_SEED}" --stop_after "${B9_STOP_AFTER:-0}" "${X[@]}" \
      || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
  if [[ "${DRY_RUN}" != 1 && ! -f "${LD}/lora.safetensors" ]]; then
    finish "중단" null "${arm} 학습이 step $(tail -1 "${LD}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B9_STOP_AFTER; 같은 명령으로 이어서)" "${LD}"
    exit 130
  fi
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.jepa_reward.plot_loss --log "${LD}" --id "${TODO_ID}" --name "${TODO_NAME}" --arm "${arm}" \
      --copy_to "$(wd_train_eval "${MD[${arm}]}")" || echo "[B9] ${arm} loss 곡선 건너뜀"
  run mkdir -p "${TR}"; run cp -p "${LD}/train_log.csv" "${LD}/conf.json" "${TR}/"
  [[ "${DRY_RUN}" == 1 ]] || { { train_txt "${arm}"; echo "lora_dir=${LD}"; } > "${TR}/train_settings.txt.tmp" && mv "${TR}/train_settings.txt.tmp" "${TR}/train_settings.txt"; }
done
EV=(--prompts "${EP}" --limit_prompts "${B9_EVAL_LIMIT:-0}" --n_seeds "${B9_EVAL_SEEDS}" --seed0 "${B9_EVAL_SEED0}")
for arm in "${ARMS[@]}"; do
  l="$(loss_of "${arm}")"; wd_set_dirs "${MD[${arm}]}" "${SETTING}" || die "${arm} 폴더 이름 실패" 2; G="${RECORD_DIR}/gen"
  [[ -n "${l}" && -z "${LDS[${arm}]:-}" ]] && LDS[${arm}]="$(wd_lora_reuse "${MD[${arm}]}" "$(lora_dir "${arm}")" "$(train_txt "${arm}")")"
  guard_txt "${RECORD_DIR}/gen_cond.txt" "$(gen_cond_txt "${arm}" "${l:+${LDS[${arm}]}}")"
  stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" "${BB_ARG[@]}" "${EV[@]}" --out "${G}" --videos_dir "${RESULTS_DIR}" --H "${B9_GEN_H}" --W "${B9_GEN_W}" \
      --T "${B9_GEN_T}" --nfe "${B9_NFE}" --batch_size "${B9_GEN_BATCH}" --rank "${B9_RANK}" --cpu_offload "${CPU_OFFLOAD:-1}" \
      ${l:+--lora "${LDS[${arm}]}/lora.safetensors"} || die "${arm} 평가 생성 실패"
  run env PYTHONPATH="${ROOT}" "${PY}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));f=open(sys.argv[2]+'.tmp','w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(sys.argv[2]+'.tmp',sys.argv[2])" \
      "${G}/list.csv" "${RECORD_DIR}/captions.csv" || die "${arm} caption 목록 실패"
done
for arm in "${ARMS[@]}"; do
  wd_set_dirs "${MD[${arm}]}" "${SETTING}" || die "${arm} 폴더 이름 실패" 2
  stage "videophy_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" \
      --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${RECORD_DIR}/videophy" \
      --batch_size "${B9_VP_BATCH}" || die "${arm} VideoPhy 실패"
  if [[ "${B9_VP2}" == 1 ]]; then
    stage "videophy2_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${RESULTS_DIR}" \
        --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP2}" --eval_dir "${EVAL_VP2_DIR}" --record_dir "${RECORD_DIR}/videophy" \
        --batch_size "${B9_VP_BATCH}" || die "${arm} VideoPhy-2 실패"
  fi
  G="${RECORD_DIR}/gen"
  [[ "${B9_PAPER_EVAL_ONLY:-0}" == 1 ]] && continue      # 논문 평가 (VideoPhy·VideoPhy-2) 만: 정확 VJS·b5 지표 건너뜀 (표는 make_table_<model>.sh)
  stage "vjs_${arm}" gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B9_JT}" --stride "${B9_JSTRIDE}" --window center \
      --batch_size "${B9_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${RESULTS_DIR}" --list "${RECORD_DIR}/captions.csv" --out "${RECORD_DIR}/vjs" \
      || die "${arm} 정확 VJS 실패"
  [[ "${B9_SKIP_METRICS:-0}" == 1 ]] && continue
  stage "metrics_${arm}" gpu "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${G}" --out "$(wd_eval "${MD[${arm}]}" pgml_metrics "${SETTING}")/${MET_NAME}" \
      --max_frames "${B9_GEN_T}" --clip_model "${B9_CLIP_MODEL}" --batch_size "${B9_MET_BATCH}" || die "${arm} b5 지표 실패"
done
if [[ "${B9_SKIP_METRICS:-0}" == 1 ]]; then
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  finish "중단" null "B9_SKIP_METRICS=1: 학습·생성·VideoPhy·VJS 까지 끝, b5 지표·표는 CLIP model 을 정한 뒤 같은 명령 (B9_SKIP_METRICS=0)" "${ST}"; exit 130
fi
if [[ "${B9_SKIP_TABLE:-0}" == 1 ]]; then
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  finish "완료" null "arm ${ARMS[*]} 학습·생성·VideoPhy·VJS·지표 끝 (B9_SKIP_TABLE=1: 표는 make_table_<model>.sh) | $(for a in "${ARMS[@]}"; do printf '%s ' "${MD[${a}]#"${ROOT}"/}"; done)" "${ST}"
  exit 0
fi
TA=(); for arm in "${ARMS[@]}"; do TA+=(--arm_dir "${arm}=${MD[${arm}]}"); done
stage table env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b9_table "${TA[@]}" --setting "${SETTING}" --out_dir "${TABLE_DIR}" --arms "$(IFS=,; echo "${ARMS[*]}")" \
    --refs videorepa,base,baseline --verdict_ref videorepa --metrics_name "${MET_NAME}" --jepa_sign "${B9_VJS_SIGN}" --proxy_arm "${B9_PROXY_ARM}" --min_pairs "${B9_MIN_PAIRS:-6}" || die "arm 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${TABLE_DIR}/B9_table.json"
IFS=$'\t' read -r v msg <<< "$("${PY}" - "${J}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); d = r["verdict"]          # 판정은 b9_table.verdict 한 곳 (정의 = b9_table.DEFINITION)
f = lambda x: "n/a" if x is None else f"{x:.3g}"
arms = "; ".join(f"{a}: SA raw {f(s['videophy_SA_raw_mean'])} (≥0.5 {f(s['videophy_SA'])}) PC raw {f(s['videophy_PC_raw_mean'])} (≥0.5 {f(s['videophy_PC'])}) "
                 f"VP2 PC {f(s['videophy2_PC_mean'])} VJS {f(s['vjs_mean'])} u_mag {f(s['u_mag_mean'])}" for a, s in r["arms"].items())
print(d["verdict"], f"이긴 arm {d.get('winning_arms')} / 판정 arm {d.get('judged_arms')} | 대표 {d.get('arm')} − {d.get('ref')} (PC·SA 공통 짝 {d.get('n_joint')}; PC 짝 {d.get('n_pc')}, SA 짝 {d.get('n_sa')}): PC 원점수 차 {f(d.get('pc_mean_diff'))} (p {f(d.get('pc_sign_p'))}, "
      f"u_mag 보정 {f(d.get('pc_adj_effect'))} p {f(d.get('pc_adj_p'))}), SA 원점수 차 {f(d.get('sa_mean_diff'))} (p {f(d.get('sa_sign_p'))}) — {d['reason']} | {arms}",
      sep="\t")
PY
)"
finish "${v}" "$(cat "${J}")" "${msg}" "${J}" "${TABLE_DIR}/B9_table.csv" "${TABLE_DIR}/B9_table.png" "${TABLE_DIR}/B9_pairs.csv" "${ST}"
