#!/bin/bash
# B6 몸통 (online·offline 공통; 값은 shells/<MODE>/physical_aware/_cfg.sh 의 B6 절). aprx_vjs_separates_phys.sh 가 source.
#   근사 JEPA-SCORE (js_gd jepa-guidance 의 rSVD top-k, S_k = Σ_{i≤k} log σ_i) 가 IntPhys 2 타당·위반을 가르는지, 정확 JEPA-SCORE (B1)
#   와 얼마나 가깝고 얼마나 싼지.
#   1) B1 목록·정확 score (+ B6_EXTRA_B1 의 B1 폴더들, 예: online_n10) → B6_list_<SPLIT>.csv, B6_exact.jsonl (b6_report merge, CPU)
#   2) k ∈ B6_KS 마다 근사 score (b6_approx, GPU; --batch_size B6_BATCH, video 단위 이어 하기; GPU_LOCK 이 있으면 flock)
#   3) k 마다·정확 score 마다 b2_pairs (짝 차이·부호 검정) + b2_compare (complete quartet 부호 검정·AUROC) (CPU)
#   4) 표·그림 (b6_report table): Spearman (근사 대 정확), 짝 결과, 전체 video AUROC, video 당 시간·peak VRAM 대 정확
#   B6_BS1_N>0: 앞 N video 를 batch 1 로 한 번 더 재서 (B6_approx_bs1/, 시간·VRAM 만) 정확 B1 의 batch 1 값과 맞댐.
#   B6_EXACT=0 (aprx_vjs_separates_phys_main_all.sh): 정확 score 없이 SPLIT 전체 — 목록은 b1_list (LIMIT_SCENES·N_SCENES …) 로 RES_DIR 에 새로 만들고,
#     Spearman 표 대신 b6_report bytype (전체·condition·difficulty·condition×difficulty 별 짝·scene 부호 검정·AUROC, 시간·VRAM).
#     기본 (B6_EXACT=1) 동작은 그대로.
#   B6_EXACT=measure (aprx_vjs_matches_full_vjs.sh): b1_list 목록 (N_SCENES·SCENE_SEED) 의 정확 score 를 이 TODO 폴더에서 직접 잰다 — 먼저 B6_EXACT_FROM 의
#     B1 측정 폴더들에서 같은 조건의 score 를 복사 (b7_report seed, 원본은 읽기만), 남은 video 만 measure (batch BATCH, 이어 하기)
#     → 근사 → b2_pairs·b2_compare (정확·k 마다) → b7_report analyze (경향·짝 방향 일치·κ·그룹 안 순서·잔차 Spearman·판정·그림).
#   판정 (B6_EXACT 0·1, 2026-11-17 Codex r1): k 마다 b2_compare 를 alpha = B6_ALPHA (기본 0.05 / k 개수, Bonferroni) 로 → 어떤 k 가 예면 예,
#     아니면 판단 불가 (complete quartet 0 개·판정 없음) 인 k 가 있으면 판단 불가 (exit 6), 아니면 아니오. 정확 score 의 b2_compare 는 alpha 0.05.
#     b6_approx exit 3 (유한하지 않은 근사 score 가 남음) 은 실패 (exit 3, 같은 명령으로 다시). merge 는 B1 condition.json 이 서로·근사 조건과
#     (model·T·fps·window·stride 0·transform none·전처리) 같아야 함.
#   폴더: workdir/<MODE>/physical_aware/B6/{B6.json, B6_list_<SPLIT>.csv, B6_exact.jsonl, B6_approx/<SPLIT>_T=<T>_fps=<FPS>/k=<k>/,
#         B6_pairs/{exact,k=<k>}/, B6_table.{csv,json}, B6.png, log/B6.log}
TODO_TITLE="${B6_TITLE:-근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가}"
TODO_CRITERION="${B6_CRITERION:-예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05/k 개수 (Bonferroni), |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM}"
B6_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"     # _todo.sh 가 ROOT 로 cd 하기 전에 절대 경로로
source "${B6_HERE}/_todo.sh"; source "${B6_HERE}/_paths.sh"
# 1. [Parser]
B6_EXACT="${B6_EXACT:-1}"
[[ "${B6_EXACT}" == 1 ]] && need_prev B1
B6_KS="${B6_KS:-3,8,16}"; B6_P="${B6_P:-2}"; B6_Q="${B6_Q:-1}"; B6_SEED="${B6_SEED:-0}"; B6_EPS_FD="${B6_EPS_FD:-1e-3}"
B6_BATCH="${B6_BATCH:-${BATCH}}"; B6_MAX_HOURS="${B6_MAX_HOURS:-1}"; B6_BS1_N="${B6_BS1_N:-0}"
[[ -f "${IP2}/metadata.csv" || "${DRY_RUN}" == 1 ]] || die "IntPhys 2 없음: ${IP2}/metadata.csv" 3
[[ -n "${MODEL_KEY:-}" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음 (MODEL_KEY=…)" 3
TAG="${SPLIT}_T=${T}_fps=${FPS}"
export PYTHONDONTWRITEBYTECODE=1
# B1 측정 폴더마다 score·timing 파일 전부 (NGPU>1 이면 scores_s<k>of<n>.jsonl·timing_s<k>of<n>.csv shard; 같은 id 는 merge 가 유한 score 우선으로 정리)
LISTS=("${B1_DIR}/B1_list_${SPLIT}.csv"); EXS=(); SVS=(); TIMS=(); B1_OUTS=("${B1_OUT}")
read -r -a _EXTRA <<< "${B6_EXTRA_B1:-}"          # 공백으로 나눈 목록 (glob 확장 없음)
for d in "${_EXTRA[@]}"; do   # 더 쓸 B1 폴더 (같은 SPLIT·T·FPS 로 잰 것)
  [[ "${d}" = /* ]] || d="${ROOT}/${d}"
  LISTS+=("${d}/B1_list_${SPLIT}.csv"); B1_OUTS+=("${d}/B1_scores/${TAG}")
done
for o in "${B1_OUTS[@]}"; do
  n0=${#EXS[@]}
  for f in "${o}"/scores*.jsonl; do [[ -f "${f}" ]] && { EXS+=("${f}"); SVS+=("${o}/sv"); }; done
  for f in "${o}"/timing*.csv; do [[ -f "${f}" ]] && TIMS+=("${f}"); done
  if [[ ${#EXS[@]} == "${n0}" ]]; then   # 아직 없음: DRY_RUN 은 명령 조립용 자리, 실제는 아래에서 멈춤
    EXS+=("${o}/scores.jsonl"); SVS+=("${o}/sv"); TIMS+=("${o}/timing.csv")
  fi
done
if [[ "${DRY_RUN}" != 1 && "${B6_EXACT}" == 1 ]]; then
  for f in "${LISTS[@]}" "${EXS[@]}"; do [[ -f "${f}" ]] || die "B1 결과 없음: ${f} (먼저 full_vjs_measurable_intphys.sh, 같은 T·FPS)" 3; done
fi
LIST="${RES_DIR}/B6_list_${SPLIT}.csv"; EXACT="${RES_DIR}/B6_exact.jsonl"
AOUT="${RES_DIR}/B6_approx/${TAG}"; PD="${RES_DIR}/B6_pairs"; AOUT1="${RES_DIR}/B6_approx_bs1/${TAG}"
echo "[B6] (${MODE}) SPLIT=${SPLIT} T=${T} FPS=${FPS} KS=${B6_KS} p=${B6_P} q=${B6_Q} seed=${B6_SEED} eps_fd=${B6_EPS_FD} BATCH=${B6_BATCH} B1 폴더 ${#LISTS[@]} 개 B6_MAX_HOURS=${B6_MAX_HOURS}" | tee -a "${LOG}"
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
# 2. [Run]
if [[ "${B6_EXACT}" == 1 ]]; then
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b6_report merge --lists "${LISTS[@]}" --exact "${EXS[@]}" \
      --sv_dirs "${SVS[@]}" --ks "${B6_KS}" --out_list "${LIST}" --out_exact "${EXACT}" \
      --model "$(basename "${MODEL_KEY:-?}")" --T "${T}" --fps "${FPS}" --window center ${MODEL_KEY:+--model_key "${MODEL_KEY}"} \
      --data_root "${IP2}" || die "merge 실패 (B1 조건이 다르면 그 폴더를 빼거나 같은 조건으로 다시)"
else   # 정확 score 없음 (0) 또는 여기서 잼 (measure): B1 과 같은 목록 꼴로 SPLIT 의 metadata 에서 바로
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b1_list --meta "${IP2}/metadata.csv" --out "${LIST}" \
      --limit_scenes "${LIMIT_SCENES:-0}" --n_scenes "${N_SCENES:-0}" --seed "${SCENE_SEED:-0}" --n_videos "${N_VIDEOS:-0}" || die "목록 실패"
fi
if [[ "${GPU_WAIT:-0}" == 1 && "${DRY_RUN}" != 1 && "${DEVICE:-cuda}" != cpu ]]; then
  bash "$(wd_shell check/gpu_wait.sh)" || die "GPU 가 비지 않음 (gpu_wait)" 75
fi
GPU_N=$([[ "${DEVICE:-cuda}" == cpu ]] && echo 0 || echo 1)
EXOUT="${RES_DIR}/exact/${TAG}"
if [[ "${B6_EXACT}" == measure ]]; then
  read -r -a _FROM <<< "${B6_EXACT_FROM:-}"
  SRCS=(); for d in "${_FROM[@]}"; do [[ "${d}" = /* ]] || d="${ROOT}/${d}"; SRCS+=("${d}"); done
  # 실행할 조건 (measure 의 condition.json 과 같은 model·T·fps·window) 과 같은 원본만 복사
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b7_report seed --list "${LIST}" --src_dirs "${SRCS[@]}" --out "${EXOUT}" \
      --model "$(basename "${MODEL_KEY:-?}")" --T "${T}" --fps "${FPS}" --window center || die "정확 score 복사 실패"
  EXACT="${EXOUT}/scores.jsonl"
fi
trap 'finish "중단" "null" "신호를 받아 멈춤 (잰 video 는 남음, 같은 명령으로 이어서)"; exit 130' INT TERM
cd "${ORI_DIR}" || die "cd ${ORI_DIR}"
approx() {  # approx <out> <batch> [추가 인자 …]
  local o="$1" b="$2"; shift 2
  run gpu env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout --signal=TERM "$(awk -v h="${B6_MAX_HOURS}" 'BEGIN{printf "%d", h*3600}')" \
      ${NICE:+nice -n "${NICE}"} "${PY}" -m utils_local.physical_aware.b6_approx --data_root "${IP2}" --list "${LIST}" \
      --model_key "${MODEL_KEY:-?}" --out "${o}" --T "${T}" --fps "${FPS}" --window center --ks "${B6_KS}" --p "${B6_P}" --q "${B6_Q}" \
      --seed "${B6_SEED}" --eps_fd "${B6_EPS_FD}" --batch_size "${b}" --yield_gpu "${YIELD_GPU:-0}" --device "${DEVICE:-cuda}" "$@"
}
rc=0
if [[ "${B6_EXACT}" == measure ]]; then   # 정확 VJS (B1 과 같은 measure; 잰 video 는 건너뜀)
  run gpu env PYTHONPATH="${ROOT}" HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout --signal=TERM "$(awk -v h="${B6_MAX_HOURS}" 'BEGIN{printf "%d", h*3600}')" \
      ${NICE:+nice -n "${NICE}"} "${PY}" -m utils_local.jepa_score.measure --data_root "${IP2}" --list "${LIST}" --model_key "${MODEL_KEY:-?}" \
      --out "${EXOUT}" --T "${T}" --fps "${FPS}" --window center --batch_size "${BATCH}" --yield_gpu "${YIELD_GPU:-0}" --device "${DEVICE:-cuda}"
  rc=$?
fi
[[ ${rc} == 0 ]] && { approx "${AOUT}" "${B6_BATCH}"; rc=$?; }
# 정확 B1 의 batch 1 시간·VRAM 과 맞대기: B6_BS1_N>0 이면 앞 N video 를 batch 1 로 한 번 더 (시간만 씀; 판정·Spearman 은 위 AOUT)
if [[ ${rc} == 0 && "${B6_BS1_N}" -gt 0 && "${B6_BATCH}" != 1 ]]; then approx "${AOUT1}" 1 --limit "${B6_BS1_N}"; rc=$?; fi
[[ ${rc} == 75 ]] && { finish "중단" "null" "다른 GPU 작업에 양보 (같은 명령으로 이어서)" "${AOUT}"; exit 75; }
[[ ${rc} == 124 ]] && { finish "중단" "null" "시간 상한 B6_MAX_HOURS=${B6_MAX_HOURS} h (같은 명령으로 이어서)" "${AOUT}"; exit 124; }
[[ ${rc} == 143 || ${rc} == 130 ]] && { finish "중단" "null" "측정 (measure·b6_approx) 이 신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${AOUT}"; exit 130; }
[[ ${rc} == 3 ]] && die "측정이 불완전: 유한하지 않은 score 가 남은 video 가 있음 (progress.json missing; 같은 명령으로 다시 시도)" 3
[[ ${rc} == 0 ]] || die "b6_approx 실패 rc=${rc} (다시 실행하면 잰 video 는 건너뜀)" "${rc}"
pairs() {  # pairs <이름> <scores.jsonl> [alpha]
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b2_pairs --list "${LIST}" --scores "$2" --out_dir "${PD}/$1" || die "b2_pairs $1 실패"
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b2_compare --list "${LIST}" --scores "$2" --out "${PD}/$1/B2_detail.json" \
      --alpha "${3:-0.05}"
  local r=$?; [[ ${r} == 0 || ${r} == 6 ]] || die "b2_compare $1 실패 rc=${r}"
}
if [[ "${B6_EXACT}" != 0 ]]; then [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${PD}/exact"; pairs exact "${EXACT}"; fi
IFS=, read -r -a KS <<< "${B6_KS}"
# k 여럿 중 하나라도 예면 예 → k 마다 alpha 를 k 개수로 나눔 (Bonferroni). B7 (measure) 은 판정이 b7_report 라 0.05 그대로.
B6_ALPHA="${B6_ALPHA:-$(awk -v n="${#KS[@]}" 'BEGIN{printf "%.6g", 0.05 / (n > 0 ? n : 1)}')}"
[[ "${B6_EXACT}" == measure ]] && B6_ALPHA=0.05
echo "[B6] k 마다 b2_compare alpha = ${B6_ALPHA} (k ${#KS[@]} 개)" | tee -a "${LOG}"
for k in "${KS[@]}"; do pairs "k=${k}" "${AOUT}/k=${k}/scores.jsonl" "${B6_ALPHA}"; done
if [[ "${B6_EXACT}" == measure ]]; then
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b7_report analyze --list "${LIST}" --exact "${EXACT}" --approx_dir "${AOUT}" \
      --ks "${B6_KS}" --exact_timing "${EXOUT}/timing.csv" --timing_batch "${B6_BATCH}" --out_prefix "${RES_DIR}/${TODO_ID}" || die "analyze 실패"
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  IFS=$'\t' read -r v crit msg < <("${PY}" -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['verdict'], json.dumps(d['criterion'], ensure_ascii=False), d['summary'].replace(chr(9), ' '), sep=chr(9))" "${RES_DIR}/${TODO_ID}_table.json")
  finish "${v:-실패}" "${crit:-null}" "${msg:-표 읽기 실패}" "${RES_DIR}/${TODO_ID}_trend.csv" "${RES_DIR}/${TODO_ID}_order.csv" \
         "${RES_DIR}/${TODO_ID}_table.json" "${RES_DIR}/${TODO_ID}.png" "${RES_DIR}/${TODO_ID}_pairdiff.png" "${EXOUT}" "${AOUT}" "${PD}"
  exit 0
fi
if [[ "${B6_EXACT}" != 1 ]]; then
  run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b6_report bytype --list "${LIST}" --approx_dir "${AOUT}" \
      --pairs_dir "${PD}" --ks "${B6_KS}" --out_prefix "${RES_DIR}/${TODO_ID}" || die "bytype 실패"
  [[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
  IFS=$'\t' read -r v crit msg < <("${PY}" -c "
import json, sys
d = json.load(open(sys.argv[1]))
print(d['verdict'], json.dumps(d['criterion'], ensure_ascii=False), d['summary'].replace(chr(9), ' '), sep=chr(9))" "${RES_DIR}/${TODO_ID}_bytype.json")
  finish "${v:-실패}" "${crit:-null}" "${msg:-표 읽기 실패}" "${RES_DIR}/${TODO_ID}_bytype.csv" "${RES_DIR}/${TODO_ID}_bytype.json" "${RES_DIR}/${TODO_ID}.png" "${AOUT}" "${PD}"
  [[ "${v}" == "판단 불가" ]] && exit 6
  exit 0
fi
AX1=(); [[ -d "${AOUT1}" ]] && AX1=("${AOUT1}")
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b6_report table --list "${LIST}" --exact "${EXACT}" --approx_dir "${AOUT}" \
    --pairs_dir "${PD}" --exact_timing "${TIMS[@]}" --ks "${B6_KS}" --out_prefix "${RES_DIR}/B6" --timing_batch "${B6_BATCH}" \
    --approx_extra_dirs "${AX1[@]}" || die "표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
IFS=$'\t' read -r v crit msg < <(PYTHONPATH="${ROOT}" "${PY}" - "${RES_DIR}/B6_table.json" <<'PY'
import json, sys
from utils_local.physical_aware.b6_report import overall_verdict
rows = json.load(open(sys.argv[1]))["rows"]
f = lambda x, n=3: "null" if x is None else (f"{x:.{n}g}" if isinstance(x, float) else str(x))
ap = [r for r in rows if r["k"] is not None]
verdict = overall_verdict(r.get("b2_verdict") for r in ap)   # 예 > 판단 불가 > 아니오
crit = {r["method"]: {c: r.get(c) for c in ("spearman_vs_exact", "spearman_vs_exact_topk", "n_pairs", "pairs_possible_gt_impossible",
        "mean_diff", "sign_p", "auroc_all_videos", "b2_auroc_complete", "b2_verdict", "time_s_per_video", "peak_vram_mib")} for r in rows}
msg = "; ".join(f"{r['method']}: rho {f(r.get('spearman_vs_exact'), 2)}, 짝 {r.get('pairs_possible_gt_impossible')}/{r.get('n_pairs')} 타당>위반 "
                f"(p {f(r.get('sign_p'), 2)}), AUROC {f(r.get('auroc_all_videos'), 2)}, {f(r.get('time_s_per_video'), 3)} s, "
                f"{f((r.get('peak_vram_mib') or 0) / 1024, 2)} GB" for r in rows)
print(verdict, json.dumps(crit, ensure_ascii=False), msg.replace("\n", " ").replace("\t", " "), sep="\t")
PY
)
finish "${v:-실패}" "${crit:-null}" "${msg:-표 읽기 실패}" "${RES_DIR}/B6_table.csv" "${RES_DIR}/B6_table.json" "${RES_DIR}/B6.png" "${AOUT}" "${PD}"
[[ "${v}" == "판단 불가" ]] && exit 6
exit 0
