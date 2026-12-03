#!/bin/bash
# VJS triplet 선호 학습 몸통 (online·offline 공통). 진입 shell (shells/<mode>/exp_main/phy_aware/vjs/ours/vjs_triplet_*.sh) 이
#   TODO_NAME·TODO_TITLE·TODO_CRITERION·TP_* 를 정하고 source. TP_ARMS = 이번에 돌릴 arm (base · dpo_vjs · dpo_random 중; 쉼표), TP_TABLE=1 이면 마지막에 표.
#   ① triplet DB (TP_ARMS 에 dpo_* 가 있거나 TP_DB_ONLY=1 일 때; 끝난 단위는 건너뜀)
#      prompts (vjs_triplet_pref prompts: OpenVid caption 물리 사건 문장, 평가 VideoPhy·VideoPhy-2 prompt 와 안 겹침)
#      → gen (jepa_reward.gen, prompt × TP_SEEDS seed, TP_H×TP_W×TP_T NFE TP_NFE) → 정확 VJS (jepa_score.measure T TP_JT stride TP_JS center)
#      → VideoPhy SA·PC (검증용) → u_mag (b5_metrics, CLIP 없음) → db (vjs_triplet_pref db: chosen = VJS 최고, rejected = 최저, small_margin 플래그,
#      무작위 판) → 짝 latent cache (b12_pairs cache; vjs 판·random 판)
#   ② arm: base = 기존 vjs/baselines/base.sh (MODEL=wan22, 학습 없음; B9_PAPER_EVAL_ONLY=1 로 생성·VideoPhy 만) 를 같은 평가 설정으로 부른 뒤
#      여기서 VideoPhy-2·u_mag 을 더함. dpo_vjs·dpo_random = b12_train (Flow-DPO, ref = LoRA off, β TP_BETA) → 같은 평가 (lora_loss_arms_body.sh 와
#      같은 gen·VideoPhy·VideoPhy-2·b5_metrics 명령·인자).
#   ③ 표 (vjs_triplet_pref table, ref = base) → wd_table <ckpt> videophy <setting> vjs_triplet_pref/<DB 이름>
#   폴더 (shells/others/_paths.sh):
#     DB = workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/vjs_triplets/<DB 이름>/{results/{videos/*.mp4, triplets.jsonl, triplets.csv, triplets_random.csv},
#          eval/{videophy/, umag/metrics.jsonl, db_summary.json, db_videos.csv}, record/{prompts.csv, gen/, vjs/, videophy/, captions.csv, cache_vjs/, cache_random/, cond.txt}}
#     arm = workdir/<mode>/exp_main/<ckpt>/<method>/res=…/steps=…/lr=…/rank=…/batch=…/beta=…/db=<DB 이름>/seed=S/{results/videophy, eval/physical_aware/{videophy,videophy2,pgml_metrics}/<N>,
#           record/{videophy/<N>, train}}   (method = vjs_triplet_dpo · vjs_triplet_dpo_random; base = baseline 폴더 그대로)
#     LoRA = ckpt/lora_ckpt/ours/<ckpt>/<method>/vjs_triplet_pref/<hp>/seed=S/
#     실행 단위 = workdir/<mode>/exp_main/<ckpt>/_runs/physical_aware/<key>/{eval/<key>.json, record/{log, stage_times.csv}}
#   GPU: 단계마다 GPU_LOCK flock (GPU 마다) + 시작 전 gpu_guard (TP_GPU 에 다른 compute process 가 있으면 TP_IDLE_CHECKS 분 연속 빌 때까지 기다림).
#   이어 하기: 같은 명령 (gen·VJS·VideoPhy·지표는 video 단위, 학습은 resume.pt). 설정이 cond.txt 와 다르면 멈춤 (exit 2).
#   batch·진행 (2026-11-27): TP_BATCH (DPO 짝/step)·TP_GR_GPS (그룹/step)·TP_MICRO_BATCH (그룹 학습 한 호출 latent 수, 기본 1)·TP_SAVE_EVERY (resume.pt 간격,
#     기본 1)·TP_TQDM_INTERVAL (tqdm 갱신 초, 기본 30)·TP_TQDM=0 (끔). micro_batch·save_every 는 결과·폴더 이름과 무관 (cond 밖).
#   multi-GPU (2026-11-27): 진입 shell 의 --num_gpus N (env NUM_GPUS) → 학습 (DPO·그룹) 은 torchrun DDP (vjs_triplet_ddp.py, 전체 batch 는 N = 1 과 같음),
#     공유 도구 (gen·measure·videophy_eval·b5_metrics) 는 env NUM_GPUS 로 data-parallel. N 은 cond·폴더 이름 밖 (다른 N 으로 이어 하기).
TP_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
export PYTHONDONTWRITEBYTECODE=1
source "${TP_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
WAN="${WAN_CKPT:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
CKPT="$(basename "${WAN}")"
# TP_DB_KIND: gen = 생성 영상 DB (여기서 만듦), real = 실영상 (SSv2) DB (vjs_triplet_real_db_agrees_pc.sh 가 만든 것; 짝 cache 는 그 enc 폴더)
TP_DB_KIND="${TP_DB_KIND:-gen}"
case "${TP_DB_KIND}" in
  gen) DBNAME="openvid${TP_N_PROMPTS}x${TP_SEEDS}_${TP_H}x${TP_W}x${TP_T}_nfe${TP_NFE}_jT${TP_JT}s${TP_JS}"; TRES="${TP_H}x${TP_W}x${TP_T}";;
  real) DBNAME="ssv2${TR_N}x${TR_K}_jT${TR_JT}fps${TR_FPS}"; TRES="${TR_H}x${TR_W}x${TR_T}";;
  *) echo "[vjs_triplet] TP_DB_KIND 는 gen|real" >&2; exit 2;;
esac
TODO_RUN_DIR="$(wd_run "${CKPT}" "${TODO_ID}")/${DBNAME}" || exit 2   # 설정 (DB 이름) 마다 실행 폴더 (멈춘 저해상도 run 의 log·stage 시간과 섞지 않음; Codex r3)
TODO_LAYOUT=erc
source "${TP_SH_DIR}/_todo.sh"
need_ori
source "${TP_SH_DIR}/_stage.sh"
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${TP_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${TP_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
CLIP_MODEL="${TP_CLIP_MODEL-ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32}"   # lora_loss_arms_body (B9) 와 같은 기본
OPENVID="${TP_OPENVID:-${ROOT}/datasets/openvid/OpenVid-1M.csv}"
EP="$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt"          # 평가 prompt (VideoPhy 344)
VP2_TXT="${ROOT}/examples/assets/physical_aware/videophy2/full.csv"                       # 학습 prompt 에서 뺄 것 (VideoPhy-2 590)
read -r -a ARMS <<< "${TP_ARMS//,/ }"
for a in "${ARMS[@]}"; do case "${a}" in base|dpo_vjs|dpo_random|grpo_vjs|grpo_random) ;; *) die "TP_ARMS 의 '${a}' 는 base · dpo_vjs · dpo_random · grpo_vjs · grpo_random 중" 2;; esac; done
for a in "${ARMS[@]}"; do [[ "${a}" == grpo_* && "${TP_DB_KIND:-gen}" != real ]] && die "grpo_* (offline 그룹 학습) 은 실영상 DB (TP_DB_KIND=real) 만" 2; done
NEED_DB=0; [[ "${TP_DB_ONLY:-0}" == 1 ]] && NEED_DB=1; for a in "${ARMS[@]}"; do [[ "${a}" == dpo_* ]] && NEED_DB=1; done
[[ "${TP_DB_KIND}" == real ]] && NEED_DB=0   # 실영상 DB 는 vjs_triplet_real_db_agrees_pc.sh 가 만듦 (여기서는 cache 만 읽음)
NEEDF=("${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin" "${EP}"); [[ "${NEED_DB}" == 1 ]] && NEEDF+=("${OPENVID}" "${VP2_TXT}")   # OpenVid 는 생성 DB 를 만들 때만
for f in "${NEEDF[@]}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
[[ "${TP_CPU_OFFLOAD}" == 0 || "${TP_CPU_OFFLOAD}" == 1 ]] || die "TP_CPU_OFFLOAD 는 0|1" 2
[[ "${TP_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (TP_VP2=0 으로 빼기)" 3
[[ "${TP_DB_KIND}" == real || "${TP_GEN_H}x${TP_GEN_W}x${TP_GEN_T}" == "${TP_H}x${TP_W}x${TP_T}" ]] || die "평가 생성 크기 (${TP_GEN_H}x${TP_GEN_W}x${TP_GEN_T}) 는 학습 짝 크기 (${TP_H}x${TP_W}x${TP_T}) 와 같아야 함" 2
DB="$(wd_data "${CKPT}" vjs_triplets "${DBNAME}")" || die "DB 폴더 이름 실패" 2
DBR="${DB}/results"; DBE="${DB}/eval"; DBC="${DB}/record"; G="${DBC}/gen"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
DB_COND="$(printf '%s\n' "n_prompts=${TP_N_PROMPTS}" "seeds=${TP_SEEDS}" "seed0=${TP_SEED0}" "gen=${TP_H}x${TP_W}x${TP_T} nfe ${TP_NFE}" \
  "vjs=T ${TP_JT} stride ${TP_JS} center" "offload=${TP_CPU_OFFLOAD}" "vjs_sign=${TP_VJS_SIGN}" "small_frac=${TP_SMALL_FRAC}" "rand_seed=${TP_RAND_SEED}" "max_jaccard=${TP_MAX_JACCARD}" \
  "openvid=$(basename "${OPENVID}") sha256 $(fsha "${OPENVID}")" "eval_prompts=$(fsha "${EP}")" "vp2_prompts=$(fsha "${VP2_TXT}")" "wan=${WAN}" "vjepa=${JM}" "videophy=${VP1}")"
# 평가 설정 (B9 front 와 같은 이름: vp344 = videophy.txt 전체)
PSET="${TP_EVAL_SET}"
case "${PSET}" in vp344) EVL=0;; vpfirst[1-9]*) EVL="${PSET#vpfirst}";; *) die "TP_EVAL_SET 은 vp344 · vpfirst<N>: ${PSET}" 2;; esac
SETTING="$(wd_setting "${PSET}" "${TP_EVAL_SEED}" "${TP_EVAL_SEEDS}" "${TP_GEN_H}x${TP_GEN_W}x${TP_GEN_T}")" || exit 2
CLIP_TAG="$(basename "${CLIP_MODEL}" | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_' | cut -c1-40)_h$(printf '%s' "${CLIP_MODEL}" | sha256sum | cut -c1-8)"
MET_NAME="pgml_${CLIP_TAG}/metrics.jsonl"   # lora_loss_arms_body.sh 와 같은 이름
method_of() { case "$1" in base) echo baseline;; dpo_vjs) echo vjs_triplet_dpo;; dpo_random) echo vjs_triplet_dpo_random;;
  grpo_vjs) echo vjs_triplet_grpo_offline;; grpo_random) echo vjs_triplet_grpo_offline_random;; esac; }
mdir_of() {
  local m; m="$(method_of "$1")"
  if [[ "$1" == base ]]; then wd_method_dir "${CKPT}" baseline
  elif [[ "$1" == grpo_* ]]; then wd_method_dir "${CKPT}" "${m}" res="${TRES}" steps="${TP_STEPS}" lr="${TP_LR}" rank="${TP_RANK}" batch="${TP_GR_GPS}" \
         beta="${TP_BETA}" group="${TP_GR_LOSS}" db="${DBNAME}" seed="${TP_SEED}"   # batch = step 당 그룹 수
  else wd_method_dir "${CKPT}" "${m}" res="${TRES}" steps="${TP_STEPS}" lr="${TP_LR}" rank="${TP_RANK}" batch="${TP_BATCH}" beta="${TP_BETA}" \
         db="${DBNAME}" seed="${TP_SEED}"; fi
}
CDIR="${DBC}"; [[ "${TP_DB_KIND}" == real ]] && CDIR="${DBC}/enc_${TR_H}x${TR_W}x${TR_T}"
if [[ "${TP_DB_KIND}" == real && -f "${DBE}/db_summary.json" ]]; then   # DB 의 VJS 부호와 학습 부호가 같아야 (Codex r7)
  DSIGN="$("${PY}" -c "import json,sys;print(int(json.load(open(sys.argv[1]))['vjs_sign']))" "${DBE}/db_summary.json")"
  [[ "${DSIGN}" == "${TP_VJS_SIGN}" ]] || die "실영상 DB 의 vjs_sign ${DSIGN} ≠ TP_VJS_SIGN ${TP_VJS_SIGN}" 2
fi
cache_of() { case "$1" in dpo_vjs) echo "${CDIR}/cache_vjs";; dpo_random) echo "${CDIR}/cache_random";; grpo_vjs) echo "${CDIR}/group_vjs";; grpo_random) echo "${CDIR}/group_random";; esac; }
train_txt() {
  printf '%s\n' "arm=$1" "loss=$([[ "$1" == grpo_* ]] && echo "group_${TP_GR_LOSS} (vjs_group_train)" || echo "vjs_dpo (b12_train)")" "steps=${TP_STEPS}" "batch=${TP_BATCH}" "rank=${TP_RANK}" "lr=${TP_LR}" "seed=${TP_SEED}" "beta=${TP_BETA}" \
    "ref=lora_off" "db=${DB}" "pairs=$(fsha "$(cache_of "$1")/manifest.json")" "wan=${WAN}"
}
lora_dir() {
  local m; m="$(method_of "$1")"
  local g=""; [[ "$1" == grpo_* ]] && g="_${TP_GR_LOSS}_gps${TP_GR_GPS}"
  echo "${ORI_DIR}/ckpt/lora_ckpt/ours/${CKPT}/${m}/vjs_triplet_pref/r${TP_RANK}_lr${TP_LR}_bs${TP_BATCH}_steps${TP_STEPS}_beta${TP_BETA}${g}_${DBNAME}/seed=${TP_SEED}"
}
RUN_COND="$(printf '%s\n' "db_kind=${TP_DB_KIND} ${DBNAME} train_res ${TRES}" "group=${TP_GR_LOSS} gps ${TP_GR_GPS}" "$([[ "${TP_DB_KIND}" == gen ]] && printf '%s' "${DB_COND}")" "steps=${TP_STEPS}" "batch=${TP_BATCH}" "rank=${TP_RANK}" "lr=${TP_LR}" "seed=${TP_SEED}" "beta=${TP_BETA}" \
  "eval=${SETTING} nfe ${TP_NFE} gen_batch ${TP_GEN_BATCH} offload ${TP_CPU_OFFLOAD}" "vp2=${TP_VP2}" "clip=${CLIP_MODEL}")"
ST="${TODO_RUN_DIR}/record/stage_times.csv"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# GPU 문: TP_GPU 에 다른 compute process 가 있으면 TP_IDLE_CHECKS 번 (60 s 간격) 연속 빌 때까지 기다림, 처음부터 비어 있으면 바로 (gpu_guard --quick 1)
gate() {
  [[ "${DRY_RUN}" == 1 || "${TP_GATE:-1}" == 0 ]] && return 0
  local _g
  for _g in ${TP_GPU//,/ }; do                               # --num_gpus N: 쓰는 GPU 마다 (2026-11-27)
    "${PYC[@]}" -m utils_local.check.gpu_guard --gpu "${_g}" --checks "${TP_IDLE_CHECKS}" --interval 60 --max_used_mib "${TP_IDLE_MAX_MIB:-1024}" --quick 1 \
      2>&1 | tail -n 3 | tee -a "${LOG}"
    [[ ${PIPESTATUS[0]} == 0 ]] || die "gpu_guard 실패 (nvidia-smi, gpu ${_g})" 1
  done
}
# GPU 여러 장 (--num_gpus N > 1): GPU 마다 lock 을 번호 순으로 모두 잡은 뒤 실행 (단일 GPU 작업의 lock 과 같은 파일; Codex multigpu r1)
gstage() {
  local n="$1"; shift; gate
  if [[ -n "${TP_GPU_LOCKS:-}" && "${DRY_RUN}" != 1 ]]; then
    local pre=() l
    for l in ${TP_GPU_LOCKS}; do mkdir -p "$(dirname "${l}")"; pre+=(flock --no-fork "${l}"); done
    GPU_LOCK="" stage "${n}" 1 "${pre[@]}" "$@"
  else stage "${n}" 1 "$@"; fi
}
caps() {   # caps <list.csv> <captions.csv>: gen list → video,caption (lora_loss_arms_body 와 같음)
  run "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));f=open(sys.argv[2]+'.tmp','w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(sys.argv[2]+'.tmp',sys.argv[2])" "$1" "$2"
}
echo "[${TODO_ID}] (${MODE}) arms ${ARMS[*]} | DB ${DBNAME} (${DB#"${ROOT}"/}) | 학습 steps ${TP_STEPS} batch ${TP_BATCH} rank ${TP_RANK} lr ${TP_LR} β ${TP_BETA} seed ${TP_SEED} \
| 평가 ${SETTING} nfe ${TP_NFE} VP2 ${TP_VP2} | GPU ${TP_GPU} (lock ${GPU_LOCK:-없음}, 문 ${TP_IDLE_CHECKS} 분)" | tee -a "${LOG}"
cond_guard "${TODO_RUN_DIR}/record/cond_${DBNAME}.txt" "${RUN_COND}"   # 설정 (DB 이름) 마다 따로: 멈춘 256×448×17 run 의 cond 와 섞지 않음
# 2. [Run]
# ① triplet DB
if [[ "${NEED_DB}" == 1 ]]; then
  cond_guard "${DBC}/cond.txt" "${DB_COND}"
  stage tp_prompts 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_pref prompts --openvid "${OPENVID}" --n "${TP_N_PROMPTS}" --camera "" \
      --max_jaccard "${TP_MAX_JACCARD}" --exclude "${EP}" --exclude "${VP2_TXT}" --out "${DBC}/prompts.csv" || die "학습 prompt 고르기 실패"
  gstage tp_gen "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${DBC}/prompts.csv" --out "${G}" --videos_dir "${DBR}/videos" \
      --n_seeds "${TP_SEEDS}" --seed0 "${TP_SEED0}" --H "${TP_H}" --W "${TP_W}" --T "${TP_T}" --nfe "${TP_NFE}" --batch_size "${TP_GEN_BATCH}" \
      --cpu_offload "${TP_CPU_OFFLOAD}" || die "DB 생성 실패 (같은 명령으로 이어서)"
  gstage tp_vjs "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${TP_JT}" --stride "${TP_JS}" --window center \
      --batch_size "${TP_JBATCH}" --yield_gpu 0 --data_root "${G}" --list "${G}/list.csv" --out "${DBC}/vjs" || die "DB 정확 VJS 실패 (같은 명령으로 이어서)"
  caps "${G}/list.csv" "${DBC}/captions.csv" || die "DB caption 목록 실패"
  gstage tp_videophy "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${DBR}/videos" --captions "${DBC}/captions.csv" \
      --ckpt "${VP1}" --eval_dir "${DBE}/videophy" --record_dir "${DBC}/videophy" --batch_size "${TP_VP_BATCH}" || die "DB VideoPhy 실패"
  gstage tp_umag "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${G}" --out "${DBE}/umag/metrics.jsonl" --max_frames "${TP_T}" \
      --clip_model "" --batch_size "${TP_MET_BATCH}" || die "DB u_mag 실패"
  stage tp_db 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_pref db --gen_dir "${G}" --vjs_dir "${DBC}/vjs" --metrics "${DBE}/umag/metrics.jsonl" \
      --videophy "${DBE}/videophy/videophy_per_video.csv" --wan_ckpt "${WAN}" --vjepa "${JM}" --exclude "${EP}" --exclude "${VP2_TXT}" \
      --expect_pairs "${TP_N_PROMPTS}" --vjs_sign "${TP_VJS_SIGN}" --small_frac "${TP_SMALL_FRAC}" --rand_seed "${TP_RAND_SEED}" --results_dir "${DBR}" --eval_dir "${DBE}" --record_dir "${DBC}" \
      || die "triplet DB 만들기 실패"
  stage tp_cache_vjs 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs cache --pairs "${DBR}/triplets.csv" --out "${DBC}/cache_vjs" || die "짝 cache (vjs) 실패"
  stage tp_cache_random 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs cache --pairs "${DBR}/triplets_random.csv" --out "${DBC}/cache_random" \
      || die "짝 cache (random) 실패"
  if [[ "${DRY_RUN}" != 1 ]]; then
    DBMSG="$("${PY}" -c "import json,sys;s=json.load(open(sys.argv[1]));a=s['pc_agree_all'];print(f\"DB 짝 {s['n_pairs']} (small {s['n_small_margin']}): VJS chosen 의 PC 가 더 높음 {a['agree']}/{a['n']} (동점 {a['tie']}) = {a['rate_all']}, 순열 p {s['pc_perm_p']}\")" "${DBE}/db_summary.json")"
    echo "[${TODO_ID}] ${DBMSG}" | tee -a "${LOG}"
  fi
  if [[ "${TP_DB_ONLY:-0}" == 1 ]]; then
    [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
    EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
    finish "완료" "$(cat "${DBE}/db_summary.json")" "triplet DB 구축 | ${DBMSG}" "${DBE}/db_summary.json" "${DBR}/triplets.jsonl" "${ST}"; exit 0
  fi
fi
# ② arm
EV=(--prompts "${EP}" --limit_prompts "${EVL}" --n_seeds "${TP_EVAL_SEEDS}" --seed0 "${TP_EVAL_SEED}")
for arm in "${ARMS[@]}"; do
  MD="$(mdir_of "${arm}")" || die "${arm} method 폴더 이름 실패" 2
  if [[ "${arm}" == base ]]; then
    cond_guard "$(wd_record "${MD}" "${SETTING}")/tp_gen_cond.txt" "cpu_offload=${TP_CPU_OFFLOAD} nfe=${TP_NFE} gen_batch=${TP_GEN_BATCH}"   # base.sh 생성 조건에 offload 가 없어 따로 지킴 (Codex r4)
    # 기존 base (학습 없음) shell 을 같은 평가 설정으로: 생성 + VideoPhy 만 (B9_PAPER_EVAL_ONLY=1), GPU·lock 은 이 실행과 같게
    gstage base_row /usr/bin/env MODEL=wan22 EVAL_SET="${PSET}" EVAL_SEED="${TP_EVAL_SEED}" EVAL_SEEDS="${TP_EVAL_SEEDS}" NFE="${TP_NFE}" \
        H="${TP_GEN_H}" W="${TP_GEN_W}" T="${TP_GEN_T}" GEN_H="${TP_GEN_H}" GEN_W="${TP_GEN_W}" GEN_T="${TP_GEN_T}" B9_GEN_BATCH="${TP_GEN_BATCH}" B9_VP_BATCH="${TP_VP_BATCH}" B9_PAPER_EVAL_ONLY=1 CPU_OFFLOAD="${TP_CPU_OFFLOAD}" \
        B9_VIDEOPHY_CKPT="${VP1}" B9_VIDEOPHY2_CKPT="${VP2}" B9_CLIP_MODEL="${CLIP_MODEL}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES}" GPU_LOCK="" GPU_WAIT=0 YIELD_GPU=0 WAN_CKPT="${WAN}" \
        bash "${ROOT}/shells/${MODE}/exp_main/phy_aware/vjs/baselines/base.sh" || die "base (baseline) 생성·VideoPhy 실패" $?
  else
    LD="$(lora_dir "${arm}")"; CA="$(cache_of "${arm}")"
    if [[ "${arm}" == grpo_* ]]; then   # offline 그룹 상대 학습: 그룹 TP_GR_GPS 개 × K 영상 / step (DPO 의 짝 TP_BATCH × 2 영상과 같은 latent 수가 되게 기본 1 그룹 × 4)
      gstage "train_${arm}" "${PYE[@]}" -m utils_local.physical_aware.vjs_group_train --ckpt "${WAN}" --data "${CA}" --out "${LD}" --steps "${TP_STEPS}" \
          --groups_per_step "${TP_GR_GPS}" --lr "${TP_LR}" --rank "${TP_RANK}" --seed "${TP_SEED}" --beta "${TP_BETA}" --loss "${TP_GR_LOSS}" \
          --vjs_sign "${TP_VJS_SIGN}" --micro_batch "${TP_MICRO_BATCH:-1}" --save_every "${TP_SAVE_EVERY:-1}" --stop_after "${TP_STOP_AFTER:-0}" --num_gpus "${NUM_GPUS:-1}" \
          || die "${arm} 그룹 학습 실패 (같은 명령으로 resume.pt 에서 이어서)" $?
    else
    # vjs_triplet_dpo_train = b12_train 과 같은 식·conf (resume.pt·LoRA 호환) + tqdm·ETA·--save_every (2026-11-27)
    gstage "train_${arm}" "${PYE[@]}" -m utils_local.physical_aware.vjs_triplet_dpo_train --ckpt "${WAN}" --data "${CA}" --out "${LD}" --steps "${TP_STEPS}" \
        --batch_size "${TP_BATCH}" --lr "${TP_LR}" --rank "${TP_RANK}" --seed "${TP_SEED}" --dpo_beta "${TP_BETA}" --save_every "${TP_SAVE_EVERY:-1}" \
        --stop_after "${TP_STOP_AFTER:-0}" --num_gpus "${NUM_GPUS:-1}" \
        || die "${arm} Flow-DPO 학습 실패 (같은 명령으로 resume.pt 에서 이어서)" $?
    fi
    if [[ "${DRY_RUN}" != 1 && ! -f "${LD}/lora.safetensors" ]]; then
      finish "중단" null "${arm} 학습이 멈춤 (TP_STOP_AFTER; 같은 명령으로 이어서)" "${LD}"; exit 130
    fi
    TR="$(wd_train_record "${MD}")"
    run mkdir -p "${TR}"; run cp -p "${LD}/train_log.csv" "${LD}/conf.json" "${TR}/"
    [[ "${DRY_RUN}" == 1 ]] || { { train_txt "${arm}"; echo "lora_dir=${LD}"; } > "${TR}/train_settings.txt.tmp" && mv "${TR}/train_settings.txt.tmp" "${TR}/train_settings.txt"; }
    run "${PYC[@]}" -m utils_local.jepa_reward.plot_loss --log "${LD}" --id "${TODO_ID}" --name "${TODO_NAME}" --arm "${arm}" --copy_to "$(wd_train_eval "${MD}")" \
        || echo "[${TODO_ID}] ${arm} loss 곡선 건너뜀"
  fi
  wd_set_dirs "${MD}" "${SETTING}" || die "${arm} 평가 폴더 실패 (같은 폴더에 다른 생성 조건)" 2
  GA="${RECORD_DIR}/gen"
  if [[ "${arm}" != base ]]; then
    gstage "gen_${arm}" "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" "${EV[@]}" --out "${GA}" --videos_dir "${RESULTS_DIR}" --H "${TP_GEN_H}" \
        --W "${TP_GEN_W}" --T "${TP_GEN_T}" --nfe "${TP_NFE}" --batch_size "${TP_GEN_BATCH}" --rank "${TP_RANK}" --cpu_offload "${TP_CPU_OFFLOAD}" \
        --lora "${LD}/lora.safetensors" || die "${arm} 평가 생성 실패" $?
    caps "${GA}/list.csv" "${RECORD_DIR}/captions.csv" || die "${arm} caption 목록 실패"
    gstage "videophy_${arm}" "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" \
        --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${TP_VP_BATCH}" || die "${arm} VideoPhy 실패" $?
  fi
  if [[ "${TP_VP2}" == 1 ]]; then
    gstage "videophy2_${arm}" "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${RESULTS_DIR}" --captions "${RECORD_DIR}/captions.csv" \
        --ckpt "${VP2}" --eval_dir "${EVAL_VP2_DIR}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${TP_VP_BATCH}" || die "${arm} VideoPhy-2 실패" $?
  fi
  gstage "metrics_${arm}" "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${GA}" --out "$(wd_eval "${MD}" pgml_metrics "${SETTING}")/${MET_NAME}" \
      --max_frames "${TP_GEN_T}" --clip_model "${CLIP_MODEL}" --batch_size "${TP_MET_BATCH}" || die "${arm} u_mag 지표 실패" $?
done
# ③ 표 (ref = base): 세 arm 의 평가가 모두 있을 때
[[ "${TP_TABLE:-0}" == 1 ]] || { [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"; finish "완료" null "arm ${ARMS[*]} 끝 (표는 TP_TABLE=1 진입 shell)" "${ST}"; exit 0; }
TA=()
TARMS=("${ARMS[@]}")   # 표 = 이번 TP_ARMS (base 필수; Codex r6)
[[ " ${TARMS[*]} " == *" base "* ]] || die "표에는 base arm 이 있어야 함 (TP_ARMS 에 base)" 2
for arm in "${TARMS[@]}"; do
  MD="$(mdir_of "${arm}")" || die "${arm} method 폴더 이름 실패" 2
  V2=""; [[ "${TP_VP2}" == 1 ]] && V2="$(wd_eval "${MD}" videophy2 "${SETTING}")/videophy2_per_video.csv"   # TP_VP2=0 이면 옛 VP2 파일을 읽지 않음 (Codex r2)
  TA+=(--arm "${arm}=$(wd_eval "${MD}" videophy "${SETTING}")/videophy_per_video.csv,${V2},$(wd_eval "${MD}" pgml_metrics "${SETTING}")/${MET_NAME}")
done
TD="$(wd_table "${CKPT}" videophy "${SETTING}" vjs_triplet_pref "${DBNAME}")" || die "표 폴더 이름 실패" 2
NEV="$([[ "${EVL}" == 0 ]] && grep -v '^[[:space:]]*#' "${EP}" | grep -c '[^[:space:]]' || echo "${EVL}")"
stage table 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_pref table "${TA[@]}" --ref base --expect_n "$(( NEV * TP_EVAL_SEEDS ))" --need_vp2 "${TP_VP2}" --out_dir "${TD}" || die "표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
[[ -f "${DBE}/db_summary.json" ]] || die "DB 요약 없음: ${DBE}/db_summary.json" 3
msg="$("${PY}" - "${TD}/table.json" "${DBE}/db_summary.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); s = json.load(open(sys.argv[2])); f = lambda x: "n/a" if x is None else f"{x:.3g}"
arms = "; ".join(f"{k}: SA {f(v['SA'])} PC {f(v['PC'])} (raw {f(v['SA_raw'])}/{f(v['PC_raw'])}) VP2 SA {f(v['VP2_SA'])} PC {f(v['VP2_PC'])} u_mag {f(v['u_mag'])}"
                 for k, v in r["arms"].items())
d = "; ".join(f"{k}−base ΔPC raw {f(v['videophy_PC_raw']['mean_diff'])} CI {[f(x) for x in v['videophy_PC_raw']['ci95']]} p {f(v['videophy_PC_raw']['sign_p'])}"
              for k, v in r["vs_ref"].items())
a = s["pc_agree_all"]
print(f"{arms} | {d} | DB: VJS chosen PC 높음 {a['agree']}/{a['n']}")
PY
)"
finish "완료" "$(cat "${TD}/table.json")" "${msg}" "${TD}/table.json" "${TD}/table.md" "${DBE}/db_summary.json" "${ST}"
