#!/bin/bash
# B14 몸통 (online·offline 공통): motion loss LoRA arm 세 가지를 B9 (B2c) 와 같은 학습 조건으로 학습 → 생성 → VideoPhy·VideoPhy-2 평가 → arm 표.
#   motion_loss_lora_improves_phys.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION·값 (B14_*) 을 정하고 source.
#   arm (B14_ARMS): pgml_loss (L_FM + λ·PGML full) · pgml_trans_loss (L_FM + λ·PGML translation) · ours_trans_loss (L_FM + λ·LPMC translation, 주제 A 제안)
#     식·출처: utils_local/lora_train/losses/motion.py. λ 기본 = 주제 A λ(s) = λ0·(1−σ), λ0 0.1 (B14_LAMBDA_MODE sched, B14_LAMBDA0).
#     arm 별로 바꾸려면 B14_LAMBDA_MODE_<arm>, B14_LAMBDA0_<arm>, B14_LR_<arm> (바꾸면 다른 설정 폴더·다른 LoRA 폴더).
#   ① 학습 clip latent (jepa_reward/aux_data.py; B9 와 같은 clip 목록, 폴더는 method 마다 따로) ② arm 마다 LoRA (lora_train/train.py; B9 와 같은 clip 순서·noise·σ·seed·초기값)
#   ③ loss 확인 (b14_report loss: 앞 10%·뒤 10% step 의 total·L_FM·L_motion·d) — B14_GATE (d|raw|both|none) 를 못 넘으면 생성 전에 멈춤 (exit 6)
#   ④ 같은 평가 prompt (B14_PROMPTS) · seed (B14_EVAL_SEED0, prompt 당 B14_EVAL_SEEDS) 생성 ⑤ VideoPhy·VideoPhy-2 (VideoREPA 공식 평가, B8 wrapper)
#   ⑥ 표 (b14_report table = VideoREPA 논문 표 4 열: VideoPhy SA·PC 점수 ≥0.5 %, VideoPhy-2 SA·PC 점수 ≥4 %): B14 arm + B14_EXT_ARMS (예 B2c 의 6 arm).
#   표시 이름 = 사용자 제안 loss 는 "ours (<이름>)", baseline 방법은 그대로. VJS·LPMC/PGML translation·u_mag·원점수 평균 등은 표에 넣지 않음.
#   폴더 (2026-11-18 workdir 규칙, shells/others/_paths.sh): arm 마다 MDIR = workdir/<ckpt>/<method>/res=…/clips=…/steps=…/lr=…/rank=…/[lam_mode=…/]lam=…/batch=…/seed=S
#     (method: pgml_loss→pgml, pgml_trans_loss→pgml_trans, ours_trans_loss→lpmc_trans; lam_mode 는 sched 가 아닐 때만 폴더)
#       results/<prompt_name>/v<prompt 글 hash>_s<seed>.mp4 (최종 영상은 여기에만: gen --videos_dir), eval/physical_aware/{videophy,videophy2}/<setting>/, eval/train/{loss_curve*, loss_check.json},
#       record/<setting>/{gen/, captions.csv, videophy/, gen_cond.txt}, record/train/{train_log.csv, loss_curve.*, conf.json, train_settings.txt (lora_dir= 포함)}
#     <setting> = wd_setting ${B14_PROMPT_SET} ${B14_EVAL_SEED0} ${B14_EVAL_SEEDS} ${B14_GEN_H}x${B14_GEN_W}x${B14_GEN_T}  (예 vp10_seed42_256x448x17)
#     표 = workdir/<ckpt>/_tables/physical_aware/videophy/<setting>/B14/${B14_TABLE_TAG}/{B14_table.{csv,md}, record/{cond.txt, stage_times.csv}}
#     판정·log = workdir/<ckpt>/_runs/physical_aware/B14/{eval/B14.json, record/log/B14.log}
#     code 판 (motion_src 등) 은 폴더 이름이 아니라 record/train/train_settings.txt 에: 같은 설정 폴더에 다른 code 판 기록이 있으면 섞지 않고 멈춤.
#   LoRA (ckpt 경로 규칙, hp = 읽기 쉬운 앞부분 + _t<학습 설정 sha256 앞 8>):
#     baseline 방법 pgml_loss·pgml_trans_loss = ckpt/lora_ckpt/baselines/{pgml,pgmltrans}/<바탕>/B14/<hp>/seed=S/, 우리 ours_trans_loss = ckpt/lora_ckpt/ours/<바탕>/ours_trans_loss/B14/<hp>/seed=S/.
#     예외: online Wan2.2 의 pgml* 는 끝난 LoRA 가 있는 옛 자리 ckpt/lora_ckpt/ours/<바탕>/<loss>/B14/ 그대로 (2026-11-19).
#     옛 LoRA 는 record/train/train_settings.txt 의 lora_dir 로 찾음 (wd_lora_reuse: 경로 값만 다르고 설정이 같으면 옛 폴더);
#     train_settings 가 없어도 새 자리에 LoRA·resume.pt 가 없고 옛 자리 (ours/<바탕>/<loss>/B14/<같은 hp>/seed=S) 에 있으면 옛 자리를 씀 (다시 학습하지 않음).
#   학습 latent: method 마다 workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<prefix>_<H>x<W>_T=<T>_<method>/ (wd_latent_dir);
#     auto 규모 (scale_prepare) 는 공용 캐시 하나를 읽기만 (aux_data 건너뜀, manifest 안 씀).
#   이어 하기: 단계마다 python 이 끝난 단위 (step·video) 를 건너뜀 → 같은 명령. B14_STOP_AFTER=n = 학습 n step 뒤 멈춤 (resume 시험).
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh"   # shells/others/_paths.sh (wd_* 폴더 함수)
WAN="${WAN_CKPT:-${ORI_DIR:-${ROOT}}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
BB_ARG=(); [[ "${WAN_BACKBONE:-wan}" == wan ]] || BB_ARG=(--backbone "${WAN_BACKBONE}")   # 바탕 모델 backend (기본 wan = Wan2.2, 인자 없음)
BASE_MODEL="$(basename "${WAN}")"
TODO_RUN_DIR="$(wd_run "${BASE_MODEL}" "${TODO_RUN_ID:-${TODO_ID}}")" || { echo "[B14] 실행 폴더 조립 실패" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
VP1="${B14_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B14_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
read -r -a ARMS <<< "${B14_ARMS//,/ }"
for arm in "${ARMS[@]}"; do
  case "${arm}" in pgml_loss|pgml_trans_loss|ours_trans_loss) ;; *) die "B14_ARMS 에 모르는 arm: ${arm}" 2;; esac
done
for f in "${WAN}/model_index.json" "${VP1}/pytorch_model.bin" "${B14_PROMPTS}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
[[ "${B14_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B14_VP2=0 으로 빼기)" 3
CLIPS="${B14_CLIPS_CSV:-${ROOT}/examples/assets/physical_aware/b3c_train_clips.csv}"
# 학습 latent 캐시 (2026-11-19 owner: method 마다 따로) = wd_latent_dir <바탕> <prefix>_<H>x<W>_T=<T>_<arm 의 method 폴더 이름 (+ 로 이음)>
#   → workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<이름>. B9 (base 등) 와 manifest 를 서로 덮어쓰지 않게. WAN_DATA_DIR 로 바꿀 수 있음.
#   WAN_DATA_DIR = TRAIN_DATA_SHARED (_train_scale.sh scale_prepare 의 64k clip 공용 캐시) 이면 읽기만: aux_data 를 돌리지 않음 (DATA_RO=1).
data_tag() { local a; for a in "${ARMS[@]}"; do wd_method "${a}"; done | sort -u | paste -sd+; }
DATA="${WAN_DATA_DIR:-$(wd_latent_dir "${BASE_MODEL}" "${WAN_DATA_PREFIX:-wan22}_${B14_H}x${B14_W}_T=${B14_T}_$(data_tag)")}" || die "학습 latent 폴더 조립 실패" 2
DATA_RO=0; [[ -n "${TRAIN_DATA_SHARED:-}" && "${DATA}" == "${TRAIN_DATA_SHARED}" ]] && DATA_RO=1
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
src_sha() { cat "${ROOT}"/utils_local/lora_train/{train.py,losses/base.py,losses/motion.py} "${ROOT}/utils_local/jepa_reward/wan.py" \
  "${ROOT}/utils_local/physical_aware/b14_pgml_full.py" "${ROOT}/utils_local/physical_aware/b5_losses.py" | sha256sum | cut -c1-16; }   # 학습 code 지문 (Codex r3)
# arm 별 값 (없으면 공통 값)
av() { local v="B14_${1}_${2}"; local d="B14_${1}"; echo "${!v:-${!d}}"; }
SETTING="$(wd_setting "${B14_PROMPT_SET:?motion_loss_lora_improves_phys.sh 가 B14_PROMPT_SET (vp10·vp344 …) 을 정해야 함}" "${B14_EVAL_SEED0}" "${B14_EVAL_SEEDS}" \
  "${B14_GEN_H}x${B14_GEN_W}x${B14_GEN_T}")" || die "평가 설정 이름 조립 실패" 2
TABLE_DIR="$(wd_table "${BASE_MODEL}" videophy "${SETTING}" "${TODO_ID}" "${B14_TABLE_TAG:-main}")" || die "표 폴더 조립 실패" 2
ST="${TABLE_DIR}/record/stage_times.csv"; [[ "${B14_SKIP_TABLE:-0}" == 1 ]] && ST="${TODO_RUN_DIR}/record/stage_times.csv"   # B14_SKIP_TABLE=1: arm 하나 (front-end), 표 없음
# 표 단위 조건 (생성·평가 + 학습 공통값; 옛 B14/record/cond.txt 와 같은 글) → 표 폴더 record/cond.txt, 생성·평가만 → arm 의 record/<setting>/gen_cond.txt
COND_KEYS="GEN_H GEN_W GEN_T NFE EVAL_SEEDS EVAL_SEED0 H W T CLIPS STEPS BATCH RANK SEED VP2"
COND_TXT="$(for k in ${COND_KEYS}; do v="B14_${k}"; echo "${k}=${!v}"; done
  echo "eval_prompts=$(fsha "${B14_PROMPTS}")"; echo "clips_csv=$(fsha "${CLIPS}")"; echo "wan=${WAN}"; echo "videophy=${VP1}"; echo "videophy2=${VP2}")"
GEN_COND_TXT="$(for k in GEN_H GEN_W GEN_T NFE EVAL_SEEDS EVAL_SEED0 VP2; do v="B14_${k}"; echo "${k}=${!v}"; done
  echo "eval_prompts=$(fsha "${B14_PROMPTS}")"; echo "wan=${WAN}"; echo "videophy=${VP1}"; echo "videophy2=${VP2}")"
# 이미 있는 cond 가 지금 설정과 다르면 섞지 않고 멈춤 (경로 값은 wd 규칙으로 옮겨도 같게 비교: _wd_norm_settings)
cond_check() {   # cond_check <파일> <글>
  [[ -f "$1" ]] || return 0
  [[ "$(_wd_norm_settings < "$1")" == "$(printf '%s\n' "$2" | _wd_norm_settings)" ]] && return 0
  die "$1 가 지금 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "$2") "$1" | head -5 | tr '\n' ' ')" 2
}
[[ "${B14_SKIP_TABLE:-0}" == 1 ]] || cond_check "${TABLE_DIR}/record/cond.txt" "${COND_TXT}"
NCLIP="${B14_CLIPS}"; [[ "${NCLIP}" == 0 ]] && NCLIP=all    # 설정 폴더 clips= (0 = csv 전체 → all; LoRA hp 이름은 옛 꼴 그대로)
HP_COMMON="r${B14_RANK}_bs${B14_BATCH}_steps${B14_STEPS}_clips${B14_CLIPS}_${B14_H}x${B14_W}x${B14_T}"
train_txt() {
  printf '%s\n' "loss=$1" "H=${B14_H}" "W=${B14_W}" "T=${B14_T}" "clips=${B14_CLIPS}" "steps=${B14_STEPS}" "batch=${B14_BATCH}" "rank=${B14_RANK}" \
    "lr=$(av LR "$1")" "lambda_mode=$(av LAMBDA_MODE "$1")" "lambda0=$(av LAMBDA0 "$1")" "clips_csv=$(fsha "${CLIPS}")" "wan=${WAN}" "data=${DATA}" \
    "motion_src=$(src_sha)" "space=latent_x0hat"
}
hp_of() { echo "${HP_COMMON}_lr$(av LR "$1")_lam$(av LAMBDA_MODE "$1")$(av LAMBDA0 "$1")_t$(train_txt "$1" | sha256sum | cut -c1-8)"; }
mdir_of() { wd_method_dir "${BASE_MODEL}" "$1" res="${B14_H}x${B14_W}x${B14_T}" clips="${NCLIP}" steps="${B14_STEPS}" lr="$(av LR "$1")" \
  rank="${B14_RANK}" lam_mode="$(av LAMBDA_MODE "$1")" lam="$(av LAMBDA0 "$1")" batch="${B14_BATCH}" seed="${B14_SEED}"; }
lora_root_of() {   # LoRA 자리 (ckpt 경로 규칙): baseline 방법 = lora_ckpt/baselines/<방법>/<바탕>/B14, 우리 = lora_ckpt/ours/<바탕>/<loss>/B14.
  #   online Wan2.2 의 pgml* 만 끝난 LoRA 가 있는 옛 자리 (ours/<바탕>/<loss>/B14) 그대로 (FRONT_MODE online; 없으면 _paths.sh 의 WD_MODE)
  local mode="${FRONT_MODE:-${WD_MODE:-online}}"
  if [[ "${WAN_BACKBONE:-wan}" != wan || "${mode}" != online ]]; then
    case "$1" in pgml_loss) echo "${ORI_DIR}/ckpt/lora_ckpt/baselines/pgml/${BASE_MODEL}/B14"; return;; pgml_trans_loss) echo "${ORI_DIR}/ckpt/lora_ckpt/baselines/pgmltrans/${BASE_MODEL}/B14"; return;; esac
  fi
  echo "${ORI_DIR}/ckpt/lora_ckpt/ours/${BASE_MODEL}/$1/B14"
}
lora_legacy_of() {   # lora_legacy_of <arm> <새 LoRA 폴더>: 새 자리에 LoRA·resume.pt 가 없고 옛 자리 (ours/<바탕>/<loss>/B14/<같은 hp>/seed=S) 에 있으면 옛 자리
  local old; old="${ORI_DIR}/ckpt/lora_ckpt/ours/${BASE_MODEL}/$1/B14/$(hp_of "$1")/seed=${B14_SEED}"
  if [[ "${old}" != "$2" && ! -e "$2/lora.safetensors" && ! -e "$2/resume.pt" ]] && [[ -e "${old}/lora.safetensors" || -e "${old}/resume.pt" ]]; then
    echo "${old}"; else echo "$2"; fi
}
declare -A MD LD
for arm in "${ARMS[@]}"; do
  MD[${arm}]="$(mdir_of "${arm}")" || die "${arm} 설정 폴더 조립 실패" 2
  # LoRA 폴더: 새 hash 폴더, 단 설정 폴더 record/train/train_settings.txt 의 lora_dir 이 경로 값만 다르고 같은 설정이면 그 옛 폴더
  NEW_LD="$(lora_root_of "${arm}")/$(hp_of "${arm}")/seed=${B14_SEED}"
  LD[${arm}]="$(wd_lora_reuse "${MD[${arm}]}" "${NEW_LD}" "$(train_txt "${arm}")")"
  # train_settings 가 없거나 옛 lora_dir 을 못 쓸 때: 자리 규칙만 바뀐 같은 hp 의 옛 LoRA (ours/<바탕>/<loss>/B14) 가 있으면 그것 (조용히 다시 학습하지 않음)
  [[ "${LD[${arm}]}" == "${NEW_LD}" ]] && LD[${arm}]="$(lora_legacy_of "${arm}" "${NEW_LD}")"
  # 같은 설정 폴더에 다른 학습 설정 (code 판 motion_src 등) 의 기록이 있으면 섞지 않고 멈춤 (옛 code 판은 record/superseded/ 로 옮긴 뒤 다시)
  TS="$(wd_train_record "${MD[${arm}]}")/train_settings.txt"
  if [[ -f "${TS}" && "$(_wd_norm_settings < "${TS}")" != "$(train_txt "${arm}" | _wd_norm_settings)" ]]; then
    die "${arm}: ${TS} 의 학습 설정이 지금과 다름 (code 판 등; 섞지 않음): $(diff <(train_txt "${arm}" | _wd_norm_settings) <(_wd_norm_settings < "${TS}") | head -4 | tr '\n' ' ')" 2
  fi
done
echo "[B14] (${MODE}) arms=${ARMS[*]} | train ${B14_CLIPS} clip ${B14_H}×${B14_W}×${B14_T} steps=${B14_STEPS} batch=${B14_BATCH} rank=${B14_RANK} seed=${B14_SEED} \
| λ ${B14_LAMBDA_MODE} ${B14_LAMBDA0} lr ${B14_LR} (arm 별: $(for a in "${ARMS[@]}"; do printf '%s λ %s %s lr %s; ' "${a}" "$(av LAMBDA_MODE "${a}")" "$(av LAMBDA0 "${a}")" "$(av LR "${a}")"; done)) \
| eval ${SETTING} ($(wc -l < "${B14_PROMPTS}" 2>/dev/null || echo ?) prompt) nfe=${B14_NFE} | gate ${B14_GATE} | 표 ${TABLE_DIR#"${ROOT}"/}" | tee -a "${LOG}"
for arm in "${ARMS[@]}"; do echo "[B14]   ${arm} → ${MD[${arm}]#"${ROOT}"/} | LoRA ${LD[${arm}]#"${ROOT}"/}" | tee -a "${LOG}"; done
gpu() {   # GPU 단계: 남의 process 에 양보 (online; offline 서버는 혼자 씀) → lock → 명령
  if [[ "${DRY_RUN}" != 1 && "${FRONT_MODE:-${MODE:-online}}" != offline ]]; then source "$(wd_shell check/gpu_yield.sh)" && gpu_yield || return 1; fi
  if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi
}
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
put() {   # put <파일> <글>: tmp → rename
  mkdir -p "$(dirname "$1")" && printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"
}
if [[ "${DRY_RUN}" != 1 ]]; then
  if [[ "${B14_SKIP_TABLE:-0}" == 1 ]]; then mkdir -p "$(dirname "${ST}")"
  else mkdir -p "${TABLE_DIR}/record"; put "${TABLE_DIR}/record/cond.txt" "${COND_TXT}" || die "cond.txt 저장 실패"; fi
fi
stage() {   # stage <이름> <명령…>: wall 시간을 표 폴더 record/stage_times.csv 에
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  if [[ ${rc} == 130 || ${rc} == 143 ]]; then finish "중단" null "${name}: 신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit "${rc}"; fi
  return ${rc}
}
# 2. [Run]
if [[ "${DATA_RO}" == 1 ]]; then   # 공용 캐시 (scale_prepare 가 만듦): 읽기만, manifest 를 다시 쓰지 않음 (clip 목록은 train.py --expect_clips)
  [[ "${DRY_RUN}" == 1 || -f "${DATA}/manifest.json" ]] || die "공용 학습 latent 가 없음: ${DATA}/manifest.json (scale_prepare 가 먼저 만들어야 함)" 3
  echo "[B14] 학습 latent = 공용 캐시 (읽기만, aux_data 건너뜀): ${DATA}" | tee -a "${LOG}"
else
  stage aux_data gpu "${PYE[@]}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" "${BB_ARG[@]}" --clips "${CLIPS}" --root "${ROOT}" --out "${DATA}" \
      --limit "${B14_CLIPS}" --H "${B14_H}" --W "${B14_W}" --T "${B14_T}" || die "학습 clip latent 실패"
fi
# 학습 latent 폴더는 method 마다 따로지만 (manifest 는 마지막 aux_data 의 clip 목록; 같은 method 를 clip 수만 바꿔 돌리는 경우 등) → arm 학습 직전마다 manifest 가 이번 clip 목록 (csv 앞 B14_CLIPS 개)
#   인지 확인하고, 학습 뒤 conf.json 의 data (실제로 읽은 stem 목록) 도 같은지 확인 (Codex r1: 다른 실행이 중간에 manifest 를 바꾸는 경우)
want_stems() { "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));n=int(sys.argv[2]);print(','.join(os.path.splitext(os.path.basename(x['path']))[0] for x in (r[:n] if n else r)))" "${CLIPS}" "${B14_CLIPS}"; }
check_manifest() { [[ "${DRY_RUN}" == 1 || -n "${TRAIN_EXTRA:-}" || "${DATA_RO}" == 1 ]] && return 0     # 대규모 (lazy) 학습은 train.py --expect_clips 가 lock 안에서 확인
  [[ "$("${PYC[@]}" -c "import json,sys;print(','.join(json.load(open(sys.argv[1]))['stems']))" "${DATA}/manifest.json")" == "$(want_stems)" ]]; }
check_conf() { [[ "${DRY_RUN}" == 1 || -n "${TRAIN_EXTRA:-}" || "${DATA_RO}" == 1 ]] && return 0
  [[ "$("${PYC[@]}" -c "import json,sys;print(json.load(open(sys.argv[1]))['data'].split(':',1)[1])" "$1/conf.json")" == "$(want_stems)" ]]; }
# B14_REF_CONF (있으면): 비교 기준 학습 (B2c base arm) 의 conf.json → 학습 뒤 ident.data (latent 내용 sha·manifest src·model_id·prep 의 hash) 가 같은지 (Codex r7)
check_ident() { [[ "${DRY_RUN}" == 1 || -z "${B14_REF_CONF:-}" ]] && return 0
  "${PYC[@]}" -c "import json,sys;a=json.load(open(sys.argv[1]))['ident']['data'];b=json.load(open(sys.argv[2]))['ident']['data'];sys.exit(0 if a['hash']==b['hash'] else 1)" "$1/conf.json" "${B14_REF_CONF}"; }
for arm in "${ARMS[@]}"; do
  M="${MD[${arm}]}"; L="${LD[${arm}]}"; TR="$(wd_train_record "${M}")"; TE="$(wd_train_eval "${M}")"
  [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TR}" "${TE}"
  check_manifest || die "학습 latent manifest 가 이번 clip 목록과 다름 (다른 실행이 같은 폴더의 manifest 를 바꿈?) — ${DATA}/manifest.json" 2
  # manifest 확인과 학습을 같은 GPU lock 안에서 (Codex r6: lock 을 기다리는 동안 다른 실행이 manifest 를 바꾸는 경우)
  GUARD=(bash -c '[[ "$("$1" -c "import json,sys;print(\",\".join(json.load(open(sys.argv[1]))[\"stems\"]))" "$2")" == "$3" ]] \
      || { echo "[B14] manifest 가 이번 clip 목록과 다름 (lock 안 확인): $2" >&2; exit 2; }; shift 3; exec "$@"' _ "${PY}" "${DATA}/manifest.json" "$(want_stems)"); EXPECT=()
  [[ -n "${TRAIN_EXTRA:-}" || "${DATA_RO}" == 1 ]] && { GUARD=(); EXPECT=(--expect_clips "${CLIPS}" --expect_n "${B14_CLIPS}"); }   # 64,000 clip 의 stem 목록은 명령 인자로 넘길 수 없음
  stage "train_${arm}" gpu "${GUARD[@]}" \
      "${PYE[@]}" -m utils_local.lora_train.train --loss "${arm}" --ckpt "${WAN}" "${BB_ARG[@]}" ${TRAIN_EXTRA:-} "${EXPECT[@]}" --data "${DATA}" --out "${L}" \
      --steps "${B14_STEPS}" --batch_size "${B14_BATCH}" --lr "$(av LR "${arm}")" --rank "${B14_RANK}" --seed "${B14_SEED}" \
      --lambda_mode "$(av LAMBDA_MODE "${arm}")" --lambda0 "$(av LAMBDA0 "${arm}")" --stop_after "${B14_STOP_AFTER:-0}" --log_dir "${TR}" \
      || die "${arm} LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)"
  if [[ "${DRY_RUN}" != 1 && ! -f "${L}/lora.safetensors" ]]; then
    finish "중단" null "${arm} 학습이 step $(tail -1 "${TR}/train_log.csv" | cut -d, -f1) 에서 멈춤 (B14_STOP_AFTER; 같은 명령으로 이어서)" "${L}"
    exit 130
  fi
  check_conf "${L}" || die "${arm}: 학습이 읽은 clip 목록 (${L}/conf.json data) 이 이번 clip 목록과 다름" 2
  check_ident "${L}" || die "${arm}: 학습 입력 (conf.json ident.data = latent 내용·manifest src·model·전처리) 이 B2c 기준 (${B14_REF_CONF}) 과 다름" 2
  run "${PYC[@]}" -m utils_local.jepa_reward.plot_loss --log "${TR}/train_log.csv" --id "${TODO_ID}" --name "${TODO_NAME}" --arm "${arm}" \
      --copy_to "${TE}" || echo "[B14] ${arm} loss 곡선 건너뜀"
  run cp -p "${L}/conf.json" "${TR}/"
  [[ "${DRY_RUN}" == 1 ]] || put "${TR}/train_settings.txt" "$(train_txt "${arm}"; echo "lora_dir=${L}")" || die "${arm} train_settings 저장 실패"
  stage "loss_${arm}" "${PYC[@]}" -m utils_local.physical_aware.b14_report loss --log "${TR}/train_log.csv" --steps "${B14_STEPS}" \
      --out "${TE}/loss_check.json" || die "${arm} loss 확인 실패"
done
# ③ gate: motion 항이 줄지 않은 arm 이 있으면 생성 전에 멈춤 (λ·lr 을 arm 별로 바꿔 다시; 시도는 log·train_settings 에 남음)
if [[ "${DRY_RUN}" != 1 && "${B14_GATE}" != none ]]; then
  GATE_ARGS=(); for a in "${ARMS[@]}"; do GATE_ARGS+=("${a}=$(wd_train_eval "${MD[${a}]}")/loss_check.json"); done
  bad="$("${PYC[@]}" - "${B14_GATE}" "${GATE_ARGS[@]}" <<'PY'
import json, sys
gate, arms = sys.argv[1], sys.argv[2:]
bad = []
for x in arms:
    a, p = x.split("=", 1)
    r = json.load(open(p))
    ok = {"d": r["decreased_d"], "raw": r["decreased_raw"], "both": bool(r["decreased_d"]) and bool(r["decreased_raw"])}[gate]
    if not ok:
        bad.append(f"{a}(raw {r['decreased_raw']}, d {r['decreased_d']})")
print(" ".join(bad))
PY
)" || die "loss gate 계산 실패"
  if [[ -n "${bad}" ]]; then
    finish "판단 불가" null "motion 항이 줄지 않음 (gate ${B14_GATE}): ${bad} → B14_LAMBDA0_<arm>·B14_LR_<arm> 를 바꿔 같은 명령 (생성 전 멈춤)" "${TABLE_DIR}"
    exit 6
  fi
fi
EV=(--prompts "${B14_PROMPTS}" --limit_prompts 0 --n_seeds "${B14_EVAL_SEEDS}" --seed0 "${B14_EVAL_SEED0}")
for arm in "${ARMS[@]}"; do
  wd_set_dirs "${MD[${arm}]}" "${SETTING}" || die "${arm} 평가 폴더 조립 실패" 2
  G="${RECORD_DIR}/gen"
  cond_check "${RECORD_DIR}/gen_cond.txt" "${GEN_COND_TXT}"
  [[ "${DRY_RUN}" == 1 ]] || put "${RECORD_DIR}/gen_cond.txt" "${GEN_COND_TXT}" || die "${arm} gen_cond 저장 실패"
  stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" "${BB_ARG[@]}" "${EV[@]}" --out "${G}" --videos_dir "${RESULTS_DIR}" --H "${B14_GEN_H}" --W "${B14_GEN_W}" \
      --T "${B14_GEN_T}" --nfe "${B14_NFE}" --batch_size "${B14_GEN_BATCH}" --rank "${B14_RANK}" --cpu_offload "${CPU_OFFLOAD:-1}" \
      --lora "${LD[${arm}]}/lora.safetensors" || die "${arm} 평가 생성 실패"
  run "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));f=open(sys.argv[2]+'.tmp','w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(sys.argv[2]+'.tmp',sys.argv[2])" \
      "${G}/list.csv" "${RECORD_DIR}/captions.csv" || die "${arm} caption 목록 실패"
  stage "videophy_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" \
      --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${RECORD_DIR}/videophy" \
      --batch_size "${B14_VP_BATCH}" || die "${arm} VideoPhy 실패"
  if [[ "${B14_VP2}" == 1 ]]; then
    stage "videophy2_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${RESULTS_DIR}" \
        --captions "${RECORD_DIR}/captions.csv" --ckpt "${VP2}" --eval_dir "${EVAL_VP2_DIR}" --record_dir "${RECORD_DIR}/videophy" \
        --batch_size "${B14_VP_BATCH}" || die "${arm} VideoPhy-2 실패"
  fi
done
if [[ "${B14_SKIP_TABLE:-0}" == 1 ]]; then
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  finish "완료" null "arm ${ARMS[*]} 학습·생성·VideoPhy 끝 (B14_SKIP_TABLE=1: 표는 make_table_<model>.sh) | $(for a in "${ARMS[@]}"; do printf '%s ' "${MD[${a}]#"${ROOT}"/}"; done)" "${ST}"
  exit 0
fi
# ⑥ 표 = VideoREPA 논문 표 그대로 4 열 (VideoPhy SA·PC ≥0.5 %, VideoPhy-2 SA·PC ≥4 %; b14_report table = physbench/vrepa_table 와 같은 계산).
#   표시 이름: 사용자가 제안한 loss = "ours (<이름>)", baseline 방법은 그대로. B14_EXT_ARMS = "<code 이름>=<method 설정 폴더>,…" (같은 <setting> 으로 읽음)
label() { case "$1" in baseline) echo baseline;; base) echo base;; videorepa) echo VideoREPA;; aprx_vjs_loss|aprx_vjs) echo "ours (aprx_vjs)";;
  vjs_rw) echo "ours (vjs_rw)";; vjs_rw_contrastive|vjs_rw_temporal) echo "ours (vjs_rw_temporal)";; pgml_loss|pgml) echo PGML;; pgml_trans_loss|pgml_trans) echo PGML-trans;;
  ours_trans_loss|lpmc_trans) echo "ours (lpmc_trans)";; *) echo "$1";; esac; }
TA=(); SD=()
IFS=, read -r -a _ext <<< "${B14_EXT_ARMS:-}"
for x in "${_ext[@]}"; do [[ -n "${x}" ]] && { TA+=(--arm "$(label "${x%%=*}")=${x#*=}"); SD+=("${x#*=}"); }; done
for arm in "${ARMS[@]}"; do TA+=(--arm "$(label "${arm}")=${MD[${arm}]}"); SD+=("${MD[${arm}]}"); done
# 표에 묶는 모든 arm (외부 B2c 포함) 이 같은 생성 설정·prompt·seed (video 이름·caption)·평가기인지 먼저 확인 (Codex r5)
stage same "${PYC[@]}" -m utils_local.physical_aware.b14_report same --vp2 "${B14_VP2}" --setting "${SETTING}" "${SD[@]}" \
    || die "표의 arm 끼리 평가 조건이 다름 (B14_EXT_ARMS 확인)"
stage table "${PYC[@]}" -m utils_local.physical_aware.b14_report table --setting "${SETTING}" --vp2 "${B14_VP2}" "${TA[@]}" --out "${TABLE_DIR}/B14_table" || die "arm 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
msg="$("${PYC[@]}" - "${TABLE_DIR}/B14_table.csv" <<'PY'
import csv, sys
print("; ".join(" ".join(f"{k} {v}" for k, v in r.items()) for r in csv.DictReader(open(sys.argv[1]))))
PY
)"
finish "표 작성" null "${msg}" "${TABLE_DIR}/B14_table.csv" "${TABLE_DIR}/B14_table.md" "${ST}"
