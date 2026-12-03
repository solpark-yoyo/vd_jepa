#!/bin/bash
# B13 몸통 (online·offline 공통): WMReward baseline (BoN). wmreward_bon_improves_phys.sh 가 TODO_ID·TODO_NAME·TODO_TITLE·TODO_CRITERION·B13_* 를 정하고 source.
#   WMReward (CVPR 2026, arXiv 2601.10553, github facebookresearch/WMReward) = V-JEPA 2 surprise 를 reward 로 쓰는 inference-time 방법 (재학습 없음).
#   여기서는 Best-of-N: B9 의 평가 틀 (같은 VideoPhy prompt × slot seed, 같은 생성 설정 = _cfg.sh 의 B9_* 값) 에서 slot 마다 바탕 모델 (LoRA 없음) 로 후보 N 개를
#   만들고 공식 scorer (utils_local/physical_aware/wmreward_bon.py 가 공식 code 를 그대로 부름) 로 surprise 가 가장 낮은 것을 그 slot 의 출력으로.
#   후보 seed = slot seed + k·B13_SEED_STRIDE (k=0 은 slot seed = baseline arm 과 같은 noise). 출력 이름은 slot seed (b9_table 짝 키 (prompt_id, seed)).
#   ① plan (seed 표) ② 후보 k 마다 gen.py ③ 공식 surprise ④ 선택 → results, record/<setting>/gen/ ⑤ VideoPhy·VideoPhy-2 ⑥ 정확 VJS ⑦ b5 지표
#   ⑧ (B13_TABLE=1) b9_table (B9 arm + 이 arm, 같은 setting) → 표 (B9 의 다른 arm 평가가 덜 끝났으면 표는 보류, 다시 실행하면 이어서)
#   폴더 (workdir 규칙 2026-11-18, shells/others/_paths.sh · _lora_loss_arms_dirs.sh): method 폴더 M = workdir/<바탕>/wmreward/ncand=<N>/
#     M/results/<setting>/<pid>_s<slot>.mp4, M/eval/physical_aware/{videophy,videophy2,pgml_metrics}/<setting>/,
#     M/record/<setting>/{candidates.csv, cand/c<k>/, scores.jsonl, condition.json, selection.{csv,json}, gen/, captions.csv, videophy/, vjs/, b13_cond.txt, stage_times.csv}
#     B9 arm (baseline 등) 은 _lora_loss_arms_dirs.sh 의 b9_mdir 로 같은 setting 을 읽음. 표 workdir/<바탕>/_tables/physical_aware/videophy/<setting>/B13/<tag>/
#     판정 workdir/<바탕>/_runs/physical_aware/B13/eval/B13.json, log …/B13/record/log/B13.log
#   이어 하기: 단계마다 끝난 video 를 건너뜀 → 같은 명령. b13_cond.txt (후보 수·seed 간격·scorer 설정·setting) 가 다르면 섞지 않고 멈춤.
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
source "${ROOT}/shells/others/_paths.sh"
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_RUN_ID:-${TODO_ID}}")" || exit 2   # TODO_RUN_ID = front-end 의 실행 단위 이름
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
[[ -z "${B13_COND:-}" ]] || die "B13_COND 는 더 이상 쓰지 않음 (2026-11-18 workdir 규칙: B9 평가 틀 = _cfg.sh 의 B9_* 값)" 2
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"; JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${B9_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B9_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
for k in GEN_H GEN_W GEN_T NFE GEN_BATCH EVAL_LIMIT EVAL_SEEDS EVAL_SEED0 JT JSTRIDE VP2; do v="B9_${k}"; [[ -n "${!v}" ]] || die "_cfg.sh 에 ${v} 없음" 2; printf -v "E_${k}" '%s' "${!v}"; done
EP="${B13_EVAL_PROMPTS:-${B9_EVAL_PROMPTS:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}}"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
source "$(dirname "${BASH_SOURCE[0]}")/_lora_loss_arms_dirs.sh"     # B9_CKPT·SETTING·B9_TAG, b9_mdir <arm> (B9 와 같은 평가 틀)
ARM="${B13_ARM}"
[[ "$(wd_method "${ARM}" 2>/dev/null)" == wmreward ]] || die "B13_ARM '${ARM}' 은 wmreward_bon (method 폴더 wmreward) 이어야 함" 2
[[ "${B13_N_CAND}" =~ ^[1-9][0-9]*$ && "${B13_SEED_STRIDE}" =~ ^[1-9][0-9]*$ ]] || die "B13_N_CAND·B13_SEED_STRIDE 는 양의 정수" 2
(( B13_N_CAND == 1 || B13_SEED_STRIDE >= E_EVAL_SEEDS )) || die "B13_SEED_STRIDE (${B13_SEED_STRIDE}) ≥ EVAL_SEEDS (${E_EVAL_SEEDS}) 여야 후보 seed 가 겹치지 않음" 2
MDIR="$(wd_method_dir "${B9_CKPT}" "${ARM}" "ncand=${B13_N_CAND}")" || die "method 폴더 이름 실패" 2
wd_set_dirs "${MDIR}" "${SETTING}" || die "폴더 이름 실패" 2
R="${RECORD_DIR}"; MET_DIR="$(wd_eval "${MDIR}" pgml_metrics "${SETTING}")"
BASE_DIR="$(b9_mdir baseline)"; BASE_REC="$(wd_record "${BASE_DIR}" "${SETTING}")"     # B9 baseline (같은 slot seed 의 LoRA 없는 생성; 후보 0 비교)
WM="${ROOT}/utils_local/third_party/WMReward"
WMV="${B13_VJEPA_CKPT:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth}"
NEED=("${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin" "${WMV}" "${WM}/utils.py" "${WM}/vjepa2/src/models/predictor.py")
for f in "${NEED[@]}"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "없음: ${f}" 3; done
[[ "${E_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2}" 3
for d in "${R}" "${RESULTS_DIR}" "${EVAL_VP_DIR}"; do
  [[ ! -e "${d}" || -f "${R}/b13_cond.txt" ]] || die "${d} 가 이미 있는데 B13 결과가 아님 (${R}/b13_cond.txt 없음)" 2
done
# 표는 B9 arm 의 지표 파일을 같은 이름으로 읽으므로 CLIP model 이 B9 와 같아야 함 (Codex r1)
[[ "${B13_TABLE:-1}" != 1 || "${B13_CLIP_MODEL}" == "${B9_CLIP_MODEL}" ]] || die "B13_CLIP_MODEL (${B13_CLIP_MODEL}) 이 B9_CLIP_MODEL (${B9_CLIP_MODEL}) 과 다름: 표의 지표 파일이 어긋남" 2
CLIP_TAG="$(basename "${B13_CLIP_MODEL}" | tr -d '\n' | tr -c 'A-Za-z0-9._-' '_' | cut -c1-40)_h$(printf '%s' "${B13_CLIP_MODEL}" | sha256sum | cut -c1-8)"
MET_NAME="pgml_${CLIP_TAG}/metrics.jsonl"     # lora_loss_arms_body.sh 와 같은 이름 규칙 (CLIP model 별 폴더)
WM_HEAD="$(git -C "${WM}" rev-parse HEAD 2>/dev/null || echo none)"; VJ_HEAD="$(git -C "${WM}/vjepa2" rev-parse HEAD 2>/dev/null || echo none)"
B13_TXT="$(printf '%s\n' "arm=${ARM}" "n_cand=${B13_N_CAND}" "seed_stride=${B13_SEED_STRIDE}" "wmreward=${WM_HEAD}" "vjepa2=${VJ_HEAD}" "scorer_ckpt=${WMV}" \
  "scorer=rejection window16 ctx8 stride4 max seed42 img256 argmin" "setting=${SETTING}")"
if [[ -f "${R}/b13_cond.txt" && "$(< "${R}/b13_cond.txt")" != "${B13_TXT}" ]]; then
  die "${R}/b13_cond.txt 가 지금 설정과 다름 (섞지 않음; 다른 B13_ARM 으로): $(diff <(printf '%s\n' "${B13_TXT}") "${R}/b13_cond.txt" | head -4 | tr '\n' ' ')" 2
fi
echo "[B13] (${MODE}) arm=${ARM} N=${B13_N_CAND} seed stride ${B13_SEED_STRIDE} | setting ${SETTING} → ${MDIR#"${ROOT}"/} | eval ${E_EVAL_LIMIT}×${E_EVAL_SEEDS} (seed0 ${E_EVAL_SEED0}) \
${E_GEN_H}×${E_GEN_W}×${E_GEN_T} nfe=${E_NFE} gen_batch=${E_GEN_BATCH} | WMReward ${WM_HEAD:0:7} ViT-L ${WMV} | VJS T=${E_JT} stride=${E_JSTRIDE} | CLIP ${B13_CLIP_MODEL}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
export PYTHONDONTWRITEBYTECODE=1
PYE=(env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" "${PY}")
ST="${R}/stage_times.csv"
stage() {   # stage <이름> <명령…>: wall 시간을 record/<arm>/stage_times.csv 에. rc 75 (GPU 양보) 는 '중단'
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  return ${rc}
}
# 앞선 GPU 작업 (기본: 돌고 있는 vjs_loss_beats_videorepa.sh) 이 끝날 때까지 기다림 → 그 뒤 단계마다 GPU_LOCK flock. baseline 확인은 기다린 뒤에 (B9 가 아직 만드는 중일 수 있음; Codex r2)
if [[ "${DRY_RUN}" != 1 && -n "${B13_WAIT_FOR:-}" ]]; then
  # 실제 script 실행 (bash [경로/]<이름> …) 만 셈: 다른 세션의 감시 shell (bash -c '…<이름>…') 에 걸리지 않게
  WAIT_RE="^(/[^ ]*/)?bash ([^ ]*/)?${B13_WAIT_FOR//./\\.}( |\$)"
  while pgrep -f -- "${WAIT_RE}" > /dev/null; do echo "[B13] $(date '+%F %T') '${B13_WAIT_FOR}' 가 끝나기를 기다림" | tee -a "${LOG}"; sleep "${B13_WAIT_SEC:-300}"; done
  T_START=$(date +%s)   # gpu_hours 는 기다린 시간을 빼고 셈
fi
# B9 baseline 이 이 평가 틀과 같은지: B13_TABLE 과 상관없이 확인, 확인할 수 없으면 멈춤 (후보 0 비교·표가 이 생성을 씀)
[[ "${DRY_RUN}" == 1 && ! -f "${BASE_REC}/gen/list.csv" ]] && echo "[B13] DRY_RUN: B9 baseline 생성 없음 (${BASE_REC#"${ROOT}"/}/gen) — 명령 조립만" >&2
run "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon check_base --gen "${BASE_REC}/gen" --prompts "${EP}" --limit_prompts "${E_EVAL_LIMIT}" \
    --n_seeds "${E_EVAL_SEEDS}" --seed0 "${E_EVAL_SEED0}" --H "${E_GEN_H}" --W "${E_GEN_W}" --T "${E_GEN_T}" --nfe "${E_NFE}" \
    || die "B9 baseline 을 확인할 수 없음: ${BASE_REC}/gen (먼저 같은 _cfg.sh 값으로 vjs_loss_beats_videorepa.sh)" 3
GC="${BASE_REC}/gen_cond.txt"    # B9 가 쓴 생성 조건 (옛 결과를 옮긴 것에는 없을 수 있음 → 위 check_base 가 gen_conf·목록으로 확인)
if [[ -f "${GC}" ]]; then
  for x in "gen=jepa_reward.gen ${E_GEN_H}x${E_GEN_W}x${E_GEN_T} nfe ${E_NFE} batch ${E_GEN_BATCH}" "prompts=$(fsha "${EP}") limit ${E_EVAL_LIMIT}" \
           "seeds=${E_EVAL_SEED0} n ${E_EVAL_SEEDS}" "wan=${WAN}"; do
    grep -qxF -- "${x}" "${GC}" || die "B9 baseline 의 ${GC} 와 평가 틀이 다름 (${x})" 2
  done
fi
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${R}" "${RESULTS_DIR}"
  printf '%s\n' "${B13_TXT}" > "${R}/b13_cond.txt.tmp" && mv "${R}/b13_cond.txt.tmp" "${R}/b13_cond.txt"
fi
# 2. [Run]
stage plan "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon plan --prompts "${EP}" --limit_prompts "${E_EVAL_LIMIT}" --n_seeds "${E_EVAL_SEEDS}" \
    --seed0 "${E_EVAL_SEED0}" --n_cand "${B13_N_CAND}" --seed_stride "${B13_SEED_STRIDE}" --out "${R}/candidates.csv" || die "후보 seed 표 실패" 2
for ((k = 0; k < B13_N_CAND; k++)); do
  stage "gen_c${k}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${EP}" --limit_prompts "${E_EVAL_LIMIT}" \
      --n_seeds "${E_EVAL_SEEDS}" --seed0 "$(( E_EVAL_SEED0 + k * B13_SEED_STRIDE ))" --out "${R}/cand/c${k}" --H "${E_GEN_H}" --W "${E_GEN_W}" \
      --T "${E_GEN_T}" --nfe "${E_NFE}" --batch_size "${E_GEN_BATCH}" --cpu_offload "${CPU_OFFLOAD:-1}" || die "후보 c${k} 생성 실패 (같은 명령으로 이어서)"
done
stage score gpu "${PYE[@]}" -m utils_local.physical_aware.wmreward_bon score --cands "${R}/candidates.csv" --cand_root "${R}/cand" \
    --out "${R}/scores.jsonl" --batch_size "${B13_SCORE_BATCH}" --vjepa_ckpt "${WMV}" --wm_root "${WM}" || die "WMReward surprise 실패 (같은 명령으로 이어서)"
stage select "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon select --cands "${R}/candidates.csv" --cand_root "${R}/cand" --scores "${R}/scores.jsonl" \
    --gen_out "${R}/gen" --results "${RESULTS_DIR}" --captions "${R}/captions.csv" --selection "${R}/selection.csv" \
    --ref_gen "${BASE_REC}/gen" || die "BoN 선택 실패"
stage videophy gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" --captions "${R}/captions.csv" \
    --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${R}/videophy" --batch_size "${B13_VP_BATCH}" || die "VideoPhy 실패"
if [[ "${E_VP2}" == 1 ]]; then
  stage videophy2 gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${RESULTS_DIR}" --captions "${R}/captions.csv" \
      --ckpt "${VP2}" --eval_dir "${EVAL_VP2_DIR}" --record_dir "${R}/videophy" --batch_size "${B13_VP_BATCH}" || die "VideoPhy-2 실패"
fi
if [[ "${B13_VJS:-1}" == 1 ]]; then
  stage vjs gpu "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${E_JT}" --stride "${E_JSTRIDE}" --window center \
      --batch_size "${B13_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${R}/gen" --list "${R}/gen/list.csv" --out "${R}/vjs" || die "정확 VJS 실패"
fi
stage metrics gpu "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${R}/gen" --out "${MET_DIR}/${MET_NAME}" \
    --max_frames "${E_GEN_T}" --clip_model "${B13_CLIP_MODEL}" --batch_size "${B13_MET_BATCH}" || die "b5 지표 실패"
TABLE_MSG="표 안 함 (B13_TABLE=0)"
declare -A TMD    # 표의 arm → method 폴더 (B13 arm = 위 MDIR, 나머지 = B9 arm)
for a in ${B13_TABLE_ARMS//,/ }; do
  if [[ "${a}" == "${ARM}" ]]; then TMD[${a}]="${MDIR}"; else TMD[${a}]="$(b9_mdir "${a}")" || die "표 arm ${a} 의 method 폴더 실패" 2; fi
done
TABLE_DIR="$(wd_table "${B9_CKPT}" videophy "${SETTING}" "${TODO_ID}" "${B9_TAG}")" || die "표 폴더 이름 실패" 2
tab_ready() {   # Codex r2: b9_table 은 빠진 점수를 빼고도 성공하므로, 표의 arm 마다 slot 전부의 평가 점수가 있는지 먼저 확인
  local a vp m
  for a in ${B13_TABLE_ARMS//,/ }; do
    m="${TMD[${a}]}"
    vp="$(wd_eval "${m}" videophy "${SETTING}")/videophy_per_video.csv"; [[ "${E_VP2}" == 1 ]] && vp+=",$(wd_eval "${m}" videophy2 "${SETTING}")/videophy2_per_video.csv"
    run "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon check --gen "$(wd_record "${m}" "${SETTING}")/gen" --videophy "${vp}" \
        --vjs "$(wd_record "${m}" "${SETTING}")/vjs/scores.jsonl" --metrics "$(wd_eval "${m}" pgml_metrics "${SETTING}")/${MET_NAME}" \
        || { echo "[B13] 표 보류: ${a} 의 평가가 덜 끝남" | tee -a "${LOG}"; return 1; }
  done
}
if [[ "${B13_TABLE:-1}" == 1 ]] && ! tab_ready; then
  TABLE_MSG="표 보류 (표의 arm 중 평가 점수가 덜 끝난 것이 있음 → B9 가 끝난 뒤 같은 명령)"
elif [[ "${B13_TABLE:-1}" == 1 ]]; then
  TA=(); for a in ${B13_TABLE_ARMS//,/ }; do TA+=(--arm_dir "${a}=${TMD[${a}]}"); done
  if stage table "${PYC[@]}" -m utils_local.physical_aware.b9_table "${TA[@]}" --setting "${SETTING}" --arms "${B13_TABLE_ARMS}" --refs "${B13_TABLE_REFS}" \
      --verdict_ref videorepa --metrics_name "${MET_NAME}" --out_dir "${TABLE_DIR}"; then
    TABLE_MSG="표 ${TABLE_DIR#"${ROOT}"/}/B9_table.*"
  else
    TABLE_MSG="표 보류 (b9_table 거부: 다른 arm 의 정확 VJS 등이 덜 끝났을 수 있음 → B9 가 끝난 뒤 같은 명령)"
  fi
fi
# 3. [Done]
VPS="${EVAL_VP_DIR}/videophy_per_video.csv"; [[ "${E_VP2}" == 1 ]] && VPS+=",${EVAL_VP2_DIR}/videophy2_per_video.csv"
CK=("${PYC[@]}" -m utils_local.physical_aware.wmreward_bon check --gen "${R}/gen" --videophy "${VPS}" --metrics "${MET_DIR}/${MET_NAME}")
[[ "${B13_VJS:-1}" == 1 ]] && CK+=(--vjs "${R}/vjs/scores.jsonl")
[[ -z "${B13_CLIP_MODEL}" ]] && CK+=(--metric_keys lpmc_trans,pgml_trans,valid_frac,u_mag)
run "${CK[@]}"; CK_RC=$?
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
SJ="${R}/selection.json"
msg="$("${PY}" - "${SJ}" "${EVAL_VP_DIR}" "${EVAL_VP2_DIR}" <<'PY'
import csv, json, os, statistics, sys
s = json.load(open(sys.argv[1]))
def col(f, k):
    p = os.path.join(sys.argv[2] if f.startswith("videophy_") else sys.argv[3], f)
    if not os.path.exists(p):
        return "n/a"
    xs = []
    for r in csv.DictReader(open(p)):
        try: xs.append(float(r[k]))
        except (TypeError, ValueError): pass
    return f"{statistics.mean(xs):.3f} (n {len(xs)})" if xs else "n/a"
print(f"slot {s['n_slots']} × 후보 {s['n_cand']}: 고른 후보 {s['chosen_k_counts']}, surprise 평균 고른 {s['mean_chosen_surprise']:.4f} vs 후보0 {s['mean_c0_surprise']:.4f}; "
      f"후보0 vs baseline latent {s.get('c0_vs_ref')}; VideoPhy SA {col('videophy_per_video.csv','sa')} PC {col('videophy_per_video.csv','pc')}, "
      f"VideoPhy-2 SA {col('videophy2_per_video.csv','sa')} PC {col('videophy2_per_video.csv','pc')}")
PY
)"
V="예"; NOTE=""
if [[ ${CK_RC} != 0 ]]; then V="실패"; NOTE="평가 결과가 slot 모두에 있지 않음 (위 check 출력; 같은 명령으로 이어서) | "
elif [[ "${B13_VJS:-1}" != 1 || "${E_VP2}" != 1 ]]; then V="판단 불가"; NOTE="정확 VJS (B13_VJS=${B13_VJS:-1}) 또는 VideoPhy-2 (VP2=${E_VP2}) 를 건너뜀 | "; fi
finish "${V}" "$(cat "${SJ}")" "${NOTE}${msg} | ${TABLE_MSG}" "${SJ}" "${R}/selection.csv" "${R}/scores.jsonl" "${ST}"
[[ ${CK_RC} == 0 ]] || exit 1      # Codex r2: 평가 누락은 실패 exit
