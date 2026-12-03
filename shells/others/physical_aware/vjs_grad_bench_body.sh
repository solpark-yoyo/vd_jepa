#!/bin/bash
# full VJS 입력 gradient 근사 비교 몸통 (online·offline 공통). aprx_vjs_grad_matches_exact_grad.sh 가 TODO_*·GB_* 를 정하고 source.
#   ① 목록 (CPU): GB_VIDEOS_DIR 의 mp4 를 이름 순 앞 GB_N 개 → record/list.csv (이미 있으면 그대로; 다르면 멈춤)
#   ② vjs_grad_bench run (GPU): 영상마다 정확 gradient (record/ref_grad/) + 근사 방법 → record/rows.jsonl (끝난 (영상, 방법) 은 건너뜀)
#   ③ vjs_grad_bench table (CPU): eval/grad_bench.{csv,json}
#   폴더 (분석 실험, wd_analysis): workdir/_analysis/physical_aware/<결과 key>/{eval/, record/{list.csv, rows.jsonl, ref_grad/, condition.json, stage_times.csv, log/}}
TODO_LAYOUT=erc
GB_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${GB_SH_DIR}/_todo.sh" || exit 1
source "${GB_SH_DIR}/_stage.sh"
need_ori
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
[[ -e "${JM}/model.safetensors" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${JM}" 3
[[ -d "${GB_VIDEOS_DIR}" || "${DRY_RUN}" == 1 ]] || die "영상 폴더 없음: ${GB_VIDEOS_DIR}" 3
EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"; ST="${RECORD_DIR}/stage_times.csv"; LIST="${RECORD_DIR}/list.csv"
echo "[${TODO_ID}] (${MODE}) 영상 ${GB_N} 개 (${GB_VIDEOS_DIR#"${ROOT}"/}, ${GB_PATTERN}) | T=${GB_T} stride=${GB_STRIDE} | 방법 ${GB_METHODS} | ref_chunk ${GB_REF_CHUNK}" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${EVAL_DIR}" "${RECORD_DIR}"
[[ "${DRY_RUN}" == 1 || -z "${GPU_LOCK:-}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 2. [Run]
stage list 0 "${PYC[@]}" -c '
import csv,fnmatch,os,sys
d,pat,n,out=sys.argv[1],sys.argv[2],int(sys.argv[3]),sys.argv[4]
names=sorted(f for f in os.listdir(d) if fnmatch.fnmatch(f,pat))[:n]
if len(names)<n: sys.exit(f"영상 {len(names)} 개 (< {n})")
new="video\n"+"".join(f"{x}\n" for x in names)
if os.path.exists(out):
    if open(out).read()!=new: sys.exit(f"{out} 이 지금 목록과 다름 (섞지 않음; 다른 이름으로 옮기고 같은 명령)")
    sys.exit(0)
t=out+".tmp"; open(t,"w").write(new); os.replace(t,out)' "${GB_VIDEOS_DIR}" "${GB_PATTERN}" "${GB_N}" "${LIST}" || die "목록 실패" 2
stage bench 1 "${PYE[@]}" -m utils_local.physical_aware.vjs_grad_bench run --data_root "${GB_VIDEOS_DIR}" --list "${LIST}" --model_key "${JM}" \
    --T "${GB_T}" --stride "${GB_STRIDE}" --methods "${GB_METHODS}" --record_dir "${RECORD_DIR}" --gpu_lock_dir "${GB_GPU_LOCK_DIR}" --jac_chunk "${GB_JAC_CHUNK}" --ref_chunk "${GB_REF_CHUNK}" \
    --p "${GB_P}" --q "${GB_Q}" --seed "${GB_SEED}" --hcg_iters "${GB_HCG_ITERS}" --hcg_damp "${GB_HCG_DAMP}"
rc=$?
[[ ${rc} == 130 || ${rc} == 143 ]] && { finish "중단" null "신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 130; }
[[ ${rc} == 3 ]] && echo "[${TODO_ID}] 유한하지 않은 줄이 있음 (rows.jsonl ok=false; 같은 명령이 다시 시도) — 표는 ok 줄로, 결과는 미완료" | tee -a "${LOG}"
[[ ${rc} == 0 || ${rc} == 3 ]] || die "gradient 비교 실패 rc=${rc} (같은 명령으로 이어서)" "${rc}"
stage table 0 "${PYC[@]}" -m utils_local.physical_aware.vjs_grad_bench table --rows "${RECORD_DIR}/rows.jsonl" --out_dir "${EVAL_DIR}" \
    --list "${LIST}" --n "${GB_N}" --methods "${GB_METHODS}"
trc=$?
[[ ${trc} == 0 || ${trc} == 4 ]] || die "표 실패 rc=${trc}"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$(awk -F, 'NR>1{printf "%s cos %.3f peakVRAM×%s(max) time×%s; ", $1, $3, $9, $11}' "${EVAL_DIR}/grad_bench.csv")"
if [[ ${rc} == 3 || ${trc} == 4 ]]; then finish "미완료" null "빠지거나 실패한 (영상, 방법) 있음 (eval/grad_bench.json missing; 같은 명령으로 이어서) | ${msg}" "${EVAL_DIR}/grad_bench.csv" "${ST}"; exit 3; fi   # Codex r2
finish "완료" null "${msg:-표 없음}" "${EVAL_DIR}/grad_bench.csv" "${ST}"
