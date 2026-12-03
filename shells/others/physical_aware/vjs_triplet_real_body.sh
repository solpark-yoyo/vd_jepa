#!/bin/bash
# 실영상 VJS triplet DB 몸통 (online·offline 공통). 진입 shell (shells/<mode>/exp_main/phy_aware/vjs/ours/vjs_triplet_real_db_agrees_pc.sh) 이 TODO_*·TR_* 를 정하고 source.
#   data = Something-Something v2 (datasets/ssv2/raw: labels·train·validation json + tar 조각 TR_CHUNKS; 라이선스·출처 datasets/ssv2/SOURCE.md)
#   ① extract (CPU): 조각을 이어 stream 으로 풀기 → datasets/ssv2/videos/*.webm (끝까지 들어 있는 것만, 이어 하기)
#   ② select (CPU): 물리 행동 template TR_N 개 × 영상 TR_K 개 (vjs_triplet_real.choose) → mp4 변환 (DB results/videos) + pool list.csv
#   ③ 정확 VJS (GPU): jepa_score.measure T TR_JT, fps TR_FPS (V-JEPA 2 사전학습 규칙; SSv2 는 12 fps·약 4 s 라 main table 의 stride 6 × 16 = 96 frame 이 안 됨),
#      window start (12 fps 에서 앞 46 frame = DPO 입력 앞 49 frame 안; 라벨을 정한 구간과 학습 구간을 맞춤, Codex r5)
#   ④ VideoPhy SA·PC (GPU, 검증용; caption = 영상의 SSv2 label) ⑤ u_mag (GPU, b5_metrics, CLIP 없음) ⑥ db (CPU): (caption, pos = VJS 최고, neg = 최저)
#   ⑦ encode (GPU): DPO 입력 latent·emb → record/enc_<H>x<W>x<T>/{latents, emb, pairs_{vjs,random}.csv, cache_{vjs,random}}
#   폴더: DB = workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/vjs_triplets/<DB 이름>/{results/{videos, triplets.jsonl, triplets.csv},
#         eval/{videophy, umag, db_summary.json, db_videos.csv}, record/{pool/list.csv, vjs/, videophy/, cond.txt}}  (<ckpt> = 같은 실험 묶음 자리; 실영상은 Wan 과 무관)
#   실행 단위 = workdir/<mode>/exp_main/<ckpt>/_runs/physical_aware/<key>/<DB 이름>/{eval/<key>.json, record/{log, stage_times.csv}}
#   GPU: GPU_LOCK flock + gpu_guard 문 (vjs_triplet_pref_body.sh 와 같음). 이어 하기: 같은 명령. 설정이 cond.txt 와 다르면 멈춤.
TR_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
export PYTHONDONTWRITEBYTECODE=1
source "${TR_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
CKPT="$(basename "${WAN_CKPT:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}")"
DBNAME="ssv2${TR_N}x${TR_K}_jT${TR_JT}fps${TR_FPS}"
TODO_RUN_DIR="$(wd_run "${CKPT}" "${TODO_ID}")/${DBNAME}" || exit 2
TODO_LAYOUT=erc
source "${TR_SH_DIR}/_todo.sh"
need_ori
source "${TR_SH_DIR}/_stage.sh"
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${TP_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
SR="${TR_SRC:-${ROOT}/datasets/ssv2}"; RAW="${SR}/raw"; VIDS="${SR}/videos"
read -r -a CH <<< "${TR_CHUNKS}"; CHP=(); for c in "${CH[@]}"; do CHP+=("${RAW}/videos/20bn-something-something-v2-${c}"); done
for f in "${RAW}/labels.json" "${RAW}/train.json" "${CHP[@]}" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
DB="$(wd_data "${CKPT}" vjs_triplets "${DBNAME}")" || die "DB 폴더 이름 실패" 2
DBR="${DB}/results"; DBE="${DB}/eval"; DBC="${DB}/record"; POOL="${DBC}/pool"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
COND="$(printf '%s\n' "src=ssv2 chunks ${TR_CHUNKS}" "n=${TR_N}" "k=${TR_K}" "min_frames=${TR_MIN_FRAMES}" "vjs=T ${TR_JT} fps ${TR_FPS} start" \
  "vjs_sign=${TP_VJS_SIGN}" "small_frac=${TP_SMALL_FRAC}" "labels=$(fsha "${RAW}/labels.json") $(fsha "${RAW}/train.json") $(fsha "${RAW}/validation.json")" \
  "enc=${TR_H}x${TR_W}x${TR_T} rand_seed ${TP_RAND_SEED}" "vjepa=${JM}" "videophy=${VP1}" "code=$(PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}" -c 'from utils_local.physical_aware.vjs_triplet_real import DB_LOGIC_VERSION as v; print(v)')")"   # DB 결과를 바꾸는 code 판 (파일 sha 아님; 2026-11-27)
ST="${TODO_RUN_DIR}/record/stage_times.csv"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
     ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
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
echo "[${TODO_ID}] (${MODE}) SSv2 조각 ${TR_CHUNKS} | template ${TR_N} × 영상 ${TR_K} | VJS T ${TR_JT} fps ${TR_FPS} | DB ${DB#"${ROOT}"/}" | tee -a "${LOG}"
cond_guard "${DBC}/cond.txt" "${COND}"
# 2. [Run]
stage tr_extract 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_real extract --chunks "${CHP[@]}" --out "${VIDS}" || die "SSv2 풀기 실패"
stage tr_select 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_real select --labels_dir "${RAW}" --videos "${VIDS}" --n "${TR_N}" --k "${TR_K}" \
    --min_frames "${TR_MIN_FRAMES}" --pool "${POOL}" --videos_out "${DBR}/videos" --vjs_dir "${DBC}/vjs" || die "template·영상 고르기 실패"
gstage tr_vjs "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${TR_JT}" --fps "${TR_FPS}" --window start --batch_size "${TP_JBATCH}" \
    --yield_gpu 0 --data_root "${POOL}" --list "${POOL}/list.csv" --out "${DBC}/vjs" || die "실영상 정확 VJS 실패 (같은 명령으로 이어서)"
gstage tr_videophy "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${DBR}/videos" --captions "${POOL}/captions.csv" \
    --ckpt "${VP1}" --eval_dir "${DBE}/videophy" --record_dir "${DBC}/videophy" --batch_size "${TP_VP_BATCH}" || die "실영상 VideoPhy 실패"
gstage tr_umag "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${POOL}" --out "${DBE}/umag/metrics.jsonl" --max_frames 0 --clip_model "" \
    --batch_size "${TP_MET_BATCH}" || die "실영상 u_mag 실패"
stage tr_db 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_real db --pool "${POOL}" --vjs_dir "${DBC}/vjs" --metrics "${DBE}/umag/metrics.jsonl" \
    --videophy "${DBE}/videophy/videophy_per_video.csv" --vjs_sign "${TP_VJS_SIGN}" --small_frac "${TP_SMALL_FRAC}" --expect_pairs "${TR_N}" \
    --results_dir "${DBR}" --eval_dir "${DBE}" || die "실영상 triplet DB 실패"
# ⑦ DPO 입력 (GPU): pos·neg 실영상 → Wan latent (TR_H×TR_W 비율 유지 pad, 앞 TR_T frame) + caption emb → 짝 csv → b12_pairs cache (vjs·random)
WAN="${WAN_CKPT:-${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"; ENC="${DBC}/enc_${TR_H}x${TR_W}x${TR_T}"
gstage tr_encode "${PYE[@]}" -m utils_local.physical_aware.vjs_triplet_real encode --ckpt "${WAN}" --triplets "${DBR}/triplets.csv" --pool "${POOL}" \
    --out_dir "${ENC}" --H "${TR_H}" --W "${TR_W}" --T "${TR_T}" --batch_size "${TR_ENC_BATCH}" --rand_seed "${TP_RAND_SEED}" --num_gpus "${NUM_GPUS:-1}" || die "실영상 latent 인코딩 실패" $?
stage tr_cache_vjs 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs cache --pairs "${ENC}/pairs_vjs.csv" --out "${ENC}/cache_vjs" || die "짝 cache (vjs) 실패"
stage tr_cache_random 0 "${PYC[@]}" -m utils_local.physical_aware.b12_pairs cache --pairs "${ENC}/pairs_random.csv" --out "${ENC}/cache_random" || die "짝 cache (random) 실패"
stage tr_group_vjs 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_real groups --pool "${POOL}" --vjs_dir "${DBC}/vjs" --triplets "${DBR}/triplets.csv" \
    --enc_dir "${ENC}" --out "${ENC}/group_vjs" --num_gpus "${NUM_GPUS:-1}" || die "그룹 cache (vjs) 실패"
stage tr_group_random 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_triplet_real groups --pool "${POOL}" --vjs_dir "${DBC}/vjs" --triplets "${DBR}/triplets.csv" \
    --enc_dir "${ENC}" --out "${ENC}/group_random" --shuffle 1 --rand_seed "${TP_RAND_SEED}" --num_gpus "${NUM_GPUS:-1}" || die "그룹 cache (random) 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$("${PY}" -c "import json,sys;s=json.load(open(sys.argv[1]));a=s['pc_agree_all'];print(f\"실영상 DB 짝 {s['n_pairs']} (small {s['n_small_margin']}): VJS pos 의 PC 가 더 높음 {a['agree']}/{a['n']} (동점 {a['tie']}) = {a['rate_all']}, 순열 p {s['pc_perm_p']}\")" "${DBE}/db_summary.json")"
finish "완료" "$(cat "${DBE}/db_summary.json")" "${msg}" "${DBE}/db_summary.json" "${DBR}/triplets.jsonl" "${ST}"
