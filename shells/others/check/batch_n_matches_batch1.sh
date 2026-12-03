#!/bin/bash
# =====================================================================================================
# Check: 추론 batch·4-GPU shard 가 결과를 바꾸지 않음 (2026-11-27; 폐쇄망 H100 80GB × 4 에서 한 번; 이 서버에서는 돌리지 않음)
#   모든 실험이 쓰는 --num_gpus N (utils_local/common/multi_gpu.py; shell 은 env NUM_GPUS) 의 점검.
#   같은 입력을 --num_gpus 1·batch 1 로 한 번, --num_gpus N (GPUS 의 장 수)·batch (GPU 당) 로 한 번 → 항목마다 출력이 tol 안에서 같은지:
#   ① 생성 (jepa_reward/gen.py, Wan2.2, prompt BC_N_PROMPTS × seed BC_N_SEEDS = 16) ② 정확 VJS (jepa_score/measure.py)
#   ③ PGML 식 지표 (u_mag 등, physical_aware/b5_metrics.py) ④ VideoPhy (physbench/videophy_eval.py). ②–④ 는 둘 다 b1 영상 (생성 차이가 섞이지 않게).
#   GPU 마다 항목 수 ≥ batch 여야 batch N 이 실제로 돎 → 시작 전에 확인. 끊고 (다른 N 으로) 다시 돌려도 같은 결과인지는 CPU pytest (common/test_num_gpus·test_shard).
#   판정: utils_local/check/batch_equiv.py 4 개 pass (gen latent max|차|/max|A| ≤ BC_TOL_GEN 0.05 (bf16·batch kernel 차), 점수 상대 차 ≤ BC_TOL 1e-3).
#   Run:     GPUS=0,1,2,3 bash shells/others/check/batch_n_matches_batch1.sh     (DRY_RUN=1 = 명령만; 끊기면 같은 명령 → 끝난 것 건너뜀)
#   Env:     BC_N_PROMPTS (4) BC_N_SEEDS (4) BC_GEN_BATCH (4) BC_VJS_BATCH (4) BC_B5_BATCH (4) BC_VP_BATCH (4) BC_H·BC_W·BC_T (256·448·17) BC_NFE (20)
#   결과:    workdir/_analysis/physical_aware/batch_n_matches_batch1/{results/<설정>/{b1,bN_…}/ (영상), eval/<설정>/batch_equiv_*.json, record/<설정>/…}
#            <설정> = 입력·batch·GPU 수를 담은 이름 → 값을 바꾸면 새 폴더 (옛 결과를 새 설정의 결과로 쓰지 않음).
# =====================================================================================================
set -o pipefail
SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${SH_DIR}/../_common.sh" || exit 2
export WD_TOPIC=physical_aware   # 결과 자리 topic 고정 (env 로 workdir 밖을 가리키지 않게)
source "${ROOT}/shells/others/_paths.sh" || exit 2
cd "${ROOT}" || exit 1
# 1. [Parser]
GPUS="${GPUS:-0,1,2,3}"; G0="${GPUS%%,*}"; NG="$(awk -F, '{print NF}' <<< "${GPUS}")"
NP="${BC_N_PROMPTS:-4}"; NS="${BC_N_SEEDS:-4}"; H="${BC_H:-256}"; W="${BC_W:-448}"; T="${BC_T:-17}"; NFE="${BC_NFE:-20}"
GB="${BC_GEN_BATCH:-4}"; JB="${BC_VJS_BATCH:-4}"; B5B="${BC_B5_BATCH:-4}"; VB="${BC_VP_BATCH:-4}"; TOL="${BC_TOL:-1e-3}"; TOLG="${BC_TOL_GEN:-0.05}"
for v in NP NS H W T NFE GB JB B5B VB NG; do [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "[batch_check] ${v} 는 양의 정수: ${!v}" >&2; exit 2; }; done
IFS=',' read -r -a _g <<< "${GPUS}"
for x in "${_g[@]}"; do [[ "${x}" =~ ^[0-9]+$ ]] || { echo "[batch_check] GPUS 는 쉼표로 GPU 번호: ${GPUS}" >&2; exit 2; }; done
[[ "$(printf '%s\n' "${_g[@]}" | sort -u | wc -l)" == "${NG}" ]] || { echo "[batch_check] GPUS 에 같은 번호: ${GPUS}" >&2; exit 2; }
NI=$(( NP * NS )); PER=$(( NI / NG ))
for v in GB JB B5B VB; do (( PER >= ${!v} )) || { echo "[batch_check] shard 마다 항목 ${PER} 개 < ${v}=${!v} → batch N 을 확인할 수 없음 (BC_N_PROMPTS·BC_N_SEEDS 를 늘리거나 batch 를 줄임)" >&2; exit 2; }; done
CKO="${ROOT}/ckpt/original_ckpt"; WAN="${CKO}/ours/Wan2.2-TI2V-5B-Diffusers"; JM="${CKO}/vjepa2-vitl-fpc64-256"; VP1="${CKO}/evaluator/phyeval/videocon_physics"
PROMPTS="${ROOT}/examples/assets/physical_aware/prompts_vp10.txt"
NPF="$(grep -c . "${PROMPTS}" 2> /dev/null || echo 0)"; (( NP <= NPF )) || { echo "[batch_check] BC_N_PROMPTS ${NP} > prompt 파일의 ${NPF} 줄" >&2; exit 2; }
for f in "${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/config.json" "${PROMPTS}"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || { echo "[batch_check] 없음: ${f}" >&2; exit 3; }; done
BASE="$(wd_analysis batch_n_matches_batch1)" || exit 2
case "${BASE}" in "${ROOT}/workdir/"*) ;; *) echo "[batch_check] 결과 자리가 workdir 밖: ${BASE}" >&2; exit 2;; esac
KEY="p${NP}s${NS}_${H}x${W}x${T}_nfe${NFE}"; BN="bN_g${NG}_gen${GB}_vjs${JB}_b5${B5B}_vp${VB}"
RS="${BASE}/results/${KEY}"; REC="${BASE}/record/${KEY}"; EV="${BASE}/eval/${KEY}"
if [[ "${DRY_RUN}" != 1 ]]; then   # 같은 결과 폴더를 두 실행이 함께 쓰지 않게 (log 쓰기 전)
  mkdir -p "${REC}/log" "${EV}" "${RS}" && exec 9> "${REC}/.run.lock" && flock -n 9 || { echo "[batch_check] 다른 실행이 ${REC} 를 쓰는 중" >&2; exit 2; }
fi
LOG="${REC}/log/batch_n_matches_batch1.log"; [[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}")
one() { echo "+ CUDA_VISIBLE_DEVICES=${G0} $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; CUDA_VISIBLE_DEVICES="${G0}" NUM_GPUS=1 SHARD_ID=0 NUM_SHARDS=1 "$@" >> "${LOG}" 2>&1; }
many() { shift; echo "+ CUDA_VISIBLE_DEVICES=${GPUS} $* --num_gpus ${NG}" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0
  CUDA_VISIBLE_DEVICES="${GPUS}" NUM_GPUS=1 SHARD_ID=0 NUM_SHARDS=1 "$@" --num_gpus "${NG}" >> "${LOG}" 2>&1; local rc=$?; tail -n "$(( NG + 2 ))" "${LOG}"; return "${rc}"; }   # 한 명령이 GPU NG 장
cmp() { echo "+ batch_equiv $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; "${PYE[@]}" -m utils_local.check.batch_equiv "$@" 2>&1 | tee -a "${LOG}"; return "${PIPESTATUS[0]}"; }
FAIL=()
echo "[batch_check] GPUS=${GPUS} ${KEY} | ${BN} | out ${BASE#"${ROOT}"/}" | tee -a "${LOG}"
# 2. [Run]
GEN=(-m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS}" --limit_prompts "${NP}" --n_seeds "${NS}" --seed0 0 --H "${H}" --W "${W}" --T "${T}" --nfe "${NFE}" --cpu_offload 0)
one "${PYE[@]}" "${GEN[@]}" --out "${REC}/b1/gen" --videos_dir "${RS}/b1" --batch_size 1 || FAIL+=(gen_b1)
many gen "${PYE[@]}" "${GEN[@]}" --out "${REC}/${BN}/gen" --videos_dir "${RS}/${BN}" --batch_size "${GB}" || FAIL+=(gen_bN)
cmp gen --a "${REC}/b1/gen" --b "${REC}/${BN}/gen" --tol "${TOLG}" --out "${EV}/batch_equiv_gen_${BN}.json" || FAIL+=(cmp_gen)
VJ=(-m utils_local.jepa_score.measure --data_root "${REC}/b1/gen" --list "${REC}/b1/gen/list.csv" --model_key "${JM}" --T 16 --fps 4 --window center --save_sv 1 --device cuda)
one "${PYE[@]}" "${VJ[@]}" --out "${REC}/b1/vjs" --batch_size 1 || FAIL+=(vjs_b1)
many vjs "${PYE[@]}" "${VJ[@]}" --out "${REC}/${BN}/vjs" --batch_size "${JB}" || FAIL+=(vjs_bN)
cmp jsonl --a "${REC}/b1/vjs" --b "${REC}/${BN}/vjs" --keys score,sv_max,sv_min --tol "${TOL}" --out "${EV}/batch_equiv_vjs_${BN}.json" || FAIL+=(cmp_vjs)
B5=(-m utils_local.physical_aware.b5_metrics --gen_dir "${REC}/b1/gen" --device cuda)
one "${PYE[@]}" "${B5[@]}" --out "${REC}/b1/b5/metrics.jsonl" --batch_size 1 || FAIL+=(b5_b1)
many b5 "${PYE[@]}" "${B5[@]}" --out "${REC}/${BN}/b5/metrics.jsonl" --batch_size "${B5B}" || FAIL+=(b5_bN)
cmp jsonl --a "${REC}/b1/b5/metrics.jsonl" --b "${REC}/${BN}/b5/metrics.jsonl" --keys lpmc_trans,valid_frac,u_mag,pgml_trans,clip_temp,clip_text --tol "${TOL}" \
  --out "${EV}/batch_equiv_b5_${BN}.json" || FAIL+=(cmp_b5)
CAP="${REC}/captions.csv"
[[ "${DRY_RUN}" == 1 ]] || "${PYE[@]}" -c 'import csv,os,sys
r=list(csv.DictReader(open(sys.argv[1])))
with open(sys.argv[2]+".tmp","w",newline="") as f:
    w=csv.writer(f); w.writerow(["video","caption"]); [w.writerow([os.path.basename(x["video"]),x["prompt"]]) for x in r]
os.replace(sys.argv[2]+".tmp",sys.argv[2])' "${REC}/b1/gen/list.csv" "${CAP}" || FAIL+=(captions)
VP=(-m utils_local.physbench.videophy_eval --bench videophy --videos "${RS}/b1" --captions "${CAP}" --ckpt "${VP1}")
one "${PYE[@]}" "${VP[@]}" --eval_dir "${EV}/vp_b1" --record_dir "${REC}/b1/videophy" --batch_size 1 || FAIL+=(vp_b1)
many vp "${PYE[@]}" "${VP[@]}" --eval_dir "${EV}/vp_${BN}" --record_dir "${REC}/${BN}/videophy" --batch_size "${VB}" || FAIL+=(vp_bN)
cmp csv --a "${EV}/vp_b1/videophy_per_video.csv" --b "${EV}/vp_${BN}/videophy_per_video.csv" --keys sa,pc --tol "${TOL}" --out "${EV}/batch_equiv_videophy_${BN}.json" || FAIL+=(cmp_vp)
# [Done]
if (( ${#FAIL[@]} )); then echo "[batch_check] 실패·차이: ${FAIL[*]} (수치 ${EV#"${ROOT}"/}/batch_equiv_*.json, log ${LOG#"${ROOT}"/}; 같은 명령으로 이어서)" | tee -a "${LOG}"; exit 1; fi
echo "[Done] batch_check: --num_gpus ${NG} + batch N = --num_gpus 1 + batch 1 (tol gen ${TOLG}, 점수 ${TOL}) → ${EV#"${ROOT}"/}" | tee -a "${LOG}"
