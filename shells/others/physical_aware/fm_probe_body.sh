#!/bin/bash
# B17 몸통: 고정 probe 로 LoRA 학습 전·후 L_FM·motion 항 (utils_local/physical_aware/b17_probe.py). lora_keeps_fm_loss_on_probe.sh 가 TODO_ID·값 (B17_*) 을 정하고 source.
#   ① discover (CPU): B9 (B2c) Wan LoRA + VideoREPA + B14 motion arm (설정마다 마지막 code 판) → record/models.csv (+ models_excluded.csv)
#   ② probe (GPU): status_only 로 남은 unit 이 있을 때만 → flock GPU_LOCK 안에서 gpu_yield (사용자 규칙 "b" 2026-11-18: 남의 GPU process 를
#      마지막으로 본 지 B17_IDLE_MIN 분 지남; 주제 A·B (vd_pgml·vd_jepa) 의 우리 process 는 기다리지 않고 flock 순서만) 뒤 실행
#      → record/rows/<model>.jsonl (unit 마다 L_FM·motion 3 종), rows/<model>.conf.json (probe 설정·LoRA 지문)
#   ③ report (CPU): eval/B17_probe.{csv,md}, eval/B17_probe_table.json, eval/B17_probe_per_sigma.csv; 요약 json eval/B17_probe.json (finish)
#   폴더 (2026-11-18 workdir 규칙, shells/others/_paths.sh wd_analysis): workdir/_analysis/physical_aware/B17/{eval,record}/ (results/ 없음: 영상 산출물 없음),
#     log record/log/B17_probe.log, 판정 eval/B17_probe.json (TODO_ID=B17_probe 그대로: 옛 exp_add/physical_aware/B17_probe 의 파일 이름과 같게)
#   B14 LoRA 찾기: B17_B14_RECORD = workdir/<ckpt>/{pgml,pgml_trans,lpmc_trans}/**/train_settings.txt (glob, ';' 로 여럿; b17_probe patch 261118 필요)
#   이어 하기: 같은 명령 → 끝난 unit 건너뜀 (다 끝났으면 GPU 대기도 안 함). 설정이 다르면 python 이 멈춤 (섞지 않음).
source "$(dirname "${BASH_SOURCE[0]}")/../_paths.sh"   # shells/others/_paths.sh (wd_* 폴더 함수)
TODO_RUN_DIR="$(wd_analysis "${B17_ANALYSIS_ID:-B17}")" || { echo "[B17] 실행 폴더 조립 실패" >&2; exit 2; }
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
for f in "${WAN}/model_index.json" "${B17_DATA}/manifest.json"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"
MODELS="${RECORD_DIR}/models.csv"; ROWS="${RECORD_DIR}/rows"; ST="${RECORD_DIR}/stage_times.csv"
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY}")
PROBE=(-m utils_local.physical_aware.b17_probe probe --models "${MODELS}" --ckpt "${WAN}" --data "${B17_DATA}" --rows "${ROWS}"
       --n_clips "${B17_CLIPS}" --n_sigma "${B17_SIGMAS}" --n_noise "${B17_NOISE}" --noise_base "${B17_NOISE_BASE}"
       --batch_size "${B17_BATCH}" --rank "${B17_RANK}")
echo "[B17] probe clip ${B17_CLIPS} × σ ${B17_SIGMAS} × noise ${B17_NOISE} (base ${B17_NOISE_BASE}) batch ${B17_BATCH} | data ${B17_DATA} | wan ${WAN} \
| GPU: lock ${GPU_LOCK:-없음} 안에서 gpu_yield (남의 process ${B17_IDLE_MIN} 분 없음, poll ${B17_POLL} s)" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${EVAL_DIR}" "${RECORD_DIR}" "${ROWS}"
stage() {   # stage <이름> <명령…>: wall 시간을 record/stage_times.csv 에
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  return ${rc}
}
# GPU 단계: lock 을 잡고 (우리 것끼리 순서) → 그 안에서 gpu_yield (남의 GPU process 를 마지막으로 본 지 B17_IDLE_MIN 분) → 바로 실행
gpu_idle_run() {
  if [[ "${DRY_RUN}" == 1 ]]; then run "$@"; return 0; fi
  local L=(); [[ -n "${GPU_LOCK:-}" ]] && L=(flock "${GPU_LOCK}")
  run "${L[@]}" env IDLE_MIN="${B17_IDLE_MIN}" POLL="${B17_POLL}" bash -c 'source "$1" && gpu_yield || exit $?; shift; exec "$@"' \
      _ "$(wd_shell check/gpu_yield.sh)" "$@"
}
# 2. [Run]
stage discover "${PYC[@]}" -m utils_local.physical_aware.b17_probe discover --lora_root "${B17_LORA_ROOT}" --b14_record "${B17_B14_RECORD}" \
    --data "${B17_DATA}" --n_clips "${B17_CLIPS}" --b9_glob "${B17_B9_GLOB}" --ckpt "${WAN}" --require "${B17_REQUIRE}" --out "${MODELS}" \
    || die "model 목록 (discover) 실패"
rc=0
if [[ "${DRY_RUN}" == 1 ]]; then run "${PYC[@]}" "${PROBE[@]}" --status_only 1; rc=10
else "${PYC[@]}" "${PROBE[@]}" --status_only 1 2>&1 | tee -a "${LOG}"; rc=${PIPESTATUS[0]}; fi
case "${rc}" in
  0) echo "[B17] probe 모두 끝남 → GPU 안 씀" | tee -a "${LOG}" ;;
  10) stage probe gpu_idle_run "${PYE[@]}" "${PROBE[@]}" --stop_after_batches "${B17_STOP_AFTER_BATCHES}"; rc=$?
      [[ ${rc} == 130 ]] && { finish "중단" null "probe 중 신호 (같은 명령으로 이어서)"; exit 130; }
      [[ ${rc} == 0 ]] || die "probe 실패 (exit ${rc})" "${rc}" ;;
  *) die "probe 설정 확인 실패 (exit ${rc}; 설정이 옛 rows 와 다르면 섞지 않음)" "${rc}" ;;
esac
if [[ "${B17_STOP_AFTER_BATCHES}" != 0 && "${DRY_RUN}" != 1 ]]; then
  "${PYC[@]}" "${PROBE[@]}" --status_only 1 > /dev/null 2>&1
  if [[ $? == 10 ]]; then finish "중단" null "B17_STOP_AFTER_BATCHES=${B17_STOP_AFTER_BATCHES} 로 멈춤 (같은 명령으로 이어서)"; exit 0; fi
fi
stage report "${PYC[@]}" -m utils_local.physical_aware.b17_probe report --models "${MODELS}" --rows "${ROWS}" --out "${EVAL_DIR}/B17_probe" \
    || die "표 (report) 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
msg="$("${PYC[@]}" - "${EVAL_DIR}/B17_probe_table.json" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["arms"]          # 반올림 전 값으로 판정 (Codex r1)
p = lambda v: "n/a" if v is None else f"{v:+.2f}%"
f = lambda x: f"{x['arm']} [{x['setting']}] L_FM {x['L_FM']['before']:.5f}→{x['L_FM']['after']:.5f} ({p(x['L_FM']['pct'])})" + (
    f", motion {x['motion']['before']:.5g}→{x['motion']['after']:.5g} ({p(x['motion']['pct'])})" if x["motion"] else "")
print(f"L_FM 내려감 {sum(x['L_FM_down'] for x in r)}/{len(r)} arm; " + "; ".join(map(f, r)))
PY
)" || die "요약 만들기 실패"
EXTRA_JSON='"table": "eval/B17_probe.csv"' finish "표 작성" null "${msg}" "${EVAL_DIR}/B17_probe.csv" "${EVAL_DIR}/B17_probe.md" \
  "${EVAL_DIR}/B17_probe_per_sigma.csv" "${EVAL_DIR}/B17_probe_table.json" "${ST}"
