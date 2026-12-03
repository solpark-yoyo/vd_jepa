#!/bin/bash
# V-JEPA 로 만든 proxy 가 WMReward 보다 VideoPhy PC 를 잘 따라가는가 — proxy plugin 표·상하위 5 % grid 영상 자동 생성, A6000 (GT [보조 실험] [vd_jepa: aux] V-JEPA proxy vs PC, 2026-11-29)
# =====================================================================================================
# 실험 목표: V-JEPA 2 (encoder·predictor) 활용 방식으로 영상별 물리 proxy 를 만들어, OpenVid (실영상) 와 생성형 (VideoPhy prompt 100 × seed 1) 에서
#            Spearman ρ (대 VideoPhy PC) 가 WMReward 보다 크고 유의한 (순열 p < 0.05) proxy 를 찾는다 (Δρ bootstrap 구간은 따로 표시). 새 proxy = utils_local/physical_aware/vjepa_proxy/plugins.py 에 함수 하나.
# Datasets:  topk_vjs_and_wmreward_track_pc_db100 의 두 DB (읽기만): 영상 목록·4 초 clip·PC·Full VJS·WMReward·mean emb. IntPhys 2 는 쓰지 않음 (사용자 2026-11-29).
# 방법:      1) [GPU] extract: 영상마다 V-JEPA 2 ViT-L 원자료 (token 별 예측 오차·정지 기준 오차·tubelet 특징) → record/<db>/vjepa_raw_<판>/
#               판 VP_RAW_VERS (기본 "v1 v2 v3"; v3 = 논문 기반 proxy 원자료: L1 energy·token 관계·4×4 token 특징): v1 = 설정 11 개 (간격 1·2·4), v2 = 설정 11 개 (24 fps 재표본화 열, 간격 3·4·5, window 1 칸 씩)
#            0) [GPU] pool: OpenVid pool VP_POOL_N 개 (dev·보류 제외, PC 없음) 의 v3 원자료 + 섭동 4 종 (PhyProbe 식 head·JEDi 참조·VL-JEPA 식 text 대응 학습)
#            1b) [GPU] phyprobe: PhyProbe 원본 evaluator (NeurIPS 2026, PE-Core-G14) 점수 → record/<db>/phyprobe/ (비교용 외부 evaluator 행)
#            2) [CPU] table: proxy 전부 → Spearman ρ, 양쪽 순열 p (1 만) → results/proxy_pc_table.{md,csv}, eval/
#            3) [CPU] grid:  proxy 마다 <db>_all_top_bottom_<proxy>.mp4 (PC · ours · WMReward · proxy 의 Top/Bottom 5 %) → results/videos/
# 결과:      workdir/_analysis/physical_aware/vjepa_proxy_beats_wmreward/n<영상 수>/{results,eval,record}  (규모가 바뀌면 n<수> 폴더가 따로)
# Run:       GPU=2 bash shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh            (끊기면 같은 명령; 끝난 영상은 건너뜀)
#            두 GPU 한 실행: GPU=2,3 VP_NUM_GPUS=2 …   (영상 k → GPU k % 2; 값은 N=1 과 같음)    Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …
#            표·영상만 다시 (GPU 없이): VP_STAGES="table grid" …        일부 proxy 만: VP_PROXIES=surp_s2,aot_s2 …
# Env:       A6000 48 GB, conda env vd. 추정 (실측 아님): 영상당 window·설정 ≈ 280 번 forward ≈ 30 s → 200 영상 ≈ 1.7 GPU-h. 서버 규칙: GPU2·3 만, YIELD_GPU=0 GPU_WAIT=0.
# =====================================================================================================
set -o pipefail
# 임시·cache 는 공통 초기화 전에 workdir 안으로 (Codex v3 r1)
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)" || exit 2
export TMPDIR="${_root}/workdir/online/_tmp" XDG_CACHE_HOME="${_root}/workdir/online/_cache"; [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${TMPDIR}" "${XDG_CACHE_HOME}" || exit 2; unset _root
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
# 1. [Parser]
VP_STAGES="${VP_STAGES:-pool extract phyprobe table grid}"; VP_DBS="${VP_DBS:-openvid gen}"; VP_NUM_GPUS="${VP_NUM_GPUS:-1}"; VP_BATCH="${VP_BATCH:-8}"
VP_PROXIES="${VP_PROXIES:-all}"; VP_RAW_VERS="${VP_RAW_VERS:-v1 v2 v3}"; VP_POOL_N="${VP_POOL_N:-200}"; VP_POOL_PERTS="${VP_POOL_PERTS:-none,rev,shuffle,freeze,jump}";
VP_POOL_EXCLUDE="${VP_POOL_EXCLUDE:-${ROOT}/workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/record/openvid/list.csv,${ROOT}/workdir/_analysis/physical_aware/vjepa_proxy_holdout_db100/record/openvid/list.csv}";
VP_PREREG="${VP_PREREG:-}"   # 보류 영상 판정: 사전 등록 proxy (쉼표) → 표에 Δρ bootstrap Holm 판정 줄 (research_log/physical_aware/vjepa_proxy_prereg_261129.md)
VP_N_PERM="${VP_N_PERM:-10000}"; VP_FRAC="${VP_FRAC:-0.05}"
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2   # 상대 경로는 ROOT 기준 (Codex r1·r2)
export PYTHONDONTWRITEBYTECODE=1
DB100="$(realpath -m "${VP_DB100:-${ROOT}/workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100}")"
[[ "${VP_NUM_GPUS}" =~ ^[1-9][0-9]*$ && "${VP_BATCH}" =~ ^[1-9][0-9]*$ ]] || { echo "[vjepa_proxy] VP_NUM_GPUS·VP_BATCH 는 양의 정수" >&2; exit 2; }
if [[ " ${VP_STAGES} " == *" extract "* || " ${VP_STAGES} " == *" pool "* || " ${VP_STAGES} " == *" phyprobe "* ]]; then
  [[ "${GPU:-}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[vjepa_proxy] GPU=<번호 또는 쉼표 목록> 을 주세요 (A6000: 2 · 3 · 2,3)" >&2; exit 2; }
  IFS=',' read -r -a _gl <<< "${GPU}"
  for g in "${_gl[@]}"; do [[ "${g}" == 2 || "${g}" == 3 ]] || { echo "[vjepa_proxy] 이 서버는 GPU 2·3 만 (GPU=${GPU})" >&2; exit 2; }; done
  (( VP_NUM_GPUS <= ${#_gl[@]} )) || { echo "[vjepa_proxy] VP_NUM_GPUS=${VP_NUM_GPUS} > GPU 목록 ${#_gl[@]} 개" >&2; exit 2; }
  GPU="$(IFS=,; echo "${_gl[*]:0:${VP_NUM_GPUS}}")"; export CUDA_VISIBLE_DEVICES="${GPU}"
fi
export YIELD_GPU=0 GPU_WAIT=0; unset SHARD_ID NUM_SHARDS NUM_GPUS
N=""; for db in ${VP_DBS}; do
  [[ "${db}" == openvid || "${db}" == gen ]] || { echo "[vjepa_proxy] VP_DBS 는 openvid·gen: ${db}" >&2; exit 2; }
  [[ -f "${DB100}/record/${db}/list.csv" && -f "${DB100}/eval/${db}/proxy_pc_videos.csv" ]] || { echo "[vjepa_proxy] ${DB100} 에 ${db} 결과가 없음 (db100 실험을 먼저)" >&2; exit 2; }
  n="$("${PY}" -c 'import csv,sys; print(sum(1 for _ in csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8"))))' "${DB100}/record/${db}/list.csv")" || exit 2; [[ -z "${N}" || "${N}" == "${n}" ]] || { echo "[vjepa_proxy] DB 마다 영상 수가 다름 (${N} vs ${n})" >&2; exit 2; }; N="${n}"
done
EXP="$(realpath -m "${VP_EXP:-${ROOT}/workdir/_analysis/physical_aware/vjepa_proxy_beats_wmreward/n${N}}")"
case "${EXP}" in "${ROOT}/workdir/"*) ;; *) echo "[vjepa_proxy] 결과 경로는 workdir/ 안: ${EXP}" >&2; exit 2;; esac
LOG="${EXP}/record/log/vjepa_proxy_beats_wmreward.log"

detach_if_requested vjepa_proxy_beats_wmreward "${LOG}"
DBS_CSV="$(echo ${VP_DBS} | tr ' ' ',')"
echo "[vjepa_proxy] $(date '+%F %T') stages='${VP_STAGES}' dbs=${DBS_CSV} n=${N} gpu=${GPU:-none} num_gpus=${VP_NUM_GPUS} batch=${VP_BATCH} exp=${EXP}"
# 2. [Run]
run_locked() {   # 실행 하나 (같은 EXP 에 두 번 못 돌게) + 쓰는 GPU 마다 lock
  [[ "${DRY_RUN}" == 1 ]] && { run_cmd "$@"; return; }
  mkdir -p "${EXP}/record" "${ROOT}/workdir/online/_locks"
  exec 8> "${EXP}/record/.run.lock"; flock -n 8 || { echo "[vjepa_proxy] 같은 결과 폴더에 다른 실행이 있음" >&2; return 2; }
  # 결과 폴더 하나 = 입력 DB 하나 (같은 영상 수의 다른 DB 가 덮어쓰지 않게; lock 을 잡은 뒤 확인; Codex v3 r2·pp r1)
  if [[ -f "${EXP}/record/db100.txt" ]]; then [[ "$(< "${EXP}/record/db100.txt")" == "${DB100}" ]] || { echo "[vjepa_proxy] ${EXP} 는 다른 입력 DB ($(< "${EXP}/record/db100.txt")) 의 결과 → VP_EXP 를 따로" >&2; return 2; }
  else echo "${DB100}" > "${EXP}/record/db100.txt"; fi
  local fd=9 g
  if [[ -n "${GPU:-}" && ( " ${VP_STAGES} " == *" extract "* || " ${VP_STAGES} " == *" pool "* || " ${VP_STAGES} " == *" phyprobe "* ) ]]; then
    IFS=',' read -r -a _gl <<< "${GPU}"
    for g in "${_gl[@]}"; do eval "exec ${fd}> \"${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock\""; flock -n ${fd} || { echo "[vjepa_proxy] GPU ${g} lock 을 다른 실행이 쥠" >&2; return 2; }; fd=$((fd + 1)); done
  fi
  run_cmd "$@"
}
stage_extract() {
  local db v
  for v in ${VP_RAW_VERS}; do for db in ${VP_DBS}; do   # 원자료 판마다 (v1 = round 2, v2 = round 3 긴 시간 척도); 끝난 판·영상은 건너뜀
    run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${DB100}/record/${db}/list.csv" --clips "${DB100}/record/${db}/clips" \
      --out "${EXP}/record/${db}/vjepa_raw_${v}" --raw_ver "${v}" --batch_size "${VP_BATCH}" --num_gpus "${VP_NUM_GPUS}" || return $?
  done; done
}
stage_pool() {   # OpenVid pool (dev·보류 OpenVid 제외, PC 없음) 목록 → v3 원자료 (원본·섭동 4 종) — PhyProbe·JEDi·VL-JEPA 식 proxy 의 학습·참조
  local e ex=() ; IFS=',' read -r -a ex <<< "${VP_POOL_EXCLUDE},${DB100}/record/openvid/list.csv"   # 지금 평가하는 DB 의 OpenVid 도 늘 뺌 (Codex v3 r1)
  for e in "${ex[@]}"; do [[ -z "${e}" || -f "${e}" || "${DRY_RUN}" == 1 ]] || { echo "[vjepa_proxy] pool 제외 목록 없음: ${e} (보류 DB 목록이 먼저)" >&2; return 2; }; done
  run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.pool_list --data_root "${ROOT}/datasets/openvid" --exclude "$(IFS=,; echo "${ex[*]}")" --n "${VP_POOL_N}" --seed 2 \
    --out "${EXP}/record/pool/list.csv" || return $?
  run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${EXP}/record/pool/list.csv" --data_root "${ROOT}/datasets/openvid" --center_sec 4 \
    --perts "${VP_POOL_PERTS}" --out "${EXP}/record/pool/vjepa_raw_v3" --raw_ver v3 --batch_size "${VP_BATCH}" --num_gpus "${VP_NUM_GPUS}"
}
# PhyProbe 원본 evaluator (NeurIPS 2026, 공개 package; env phyprobe = python 3.11, 가중치 (head·PE-Core) 는 ckpt/original_ckpt/evaluator/phyprobe/ 에 직접)
PP_PY="${PP_PY:-${HOME}/miniconda3/envs/phyprobe/bin/python}"; PP_HF="${ROOT}/ckpt/original_ckpt/evaluator/phyprobe/hf"
stage_phyprobe() {
  local db
  [[ -x "${PP_PY}" || "${DRY_RUN}" == 1 ]] || { echo "[vjepa_proxy] PhyProbe env 없음: ${PP_PY}" >&2; return 2; }
  for db in ${VP_DBS}; do
    run_cmd env HF_HOME="${PP_HF}" HF_HUB_OFFLINE=1 PYTHONPATH="${ROOT}" "${PP_PY}" -m utils_local.physical_aware.vjepa_proxy.phyprobe_score \
      --list "${DB100}/record/${db}/list.csv" --clips "${DB100}/record/${db}/clips" --out "${EXP}/record/${db}/phyprobe" --batch_size 1 --num_gpus "${VP_NUM_GPUS}" || return $?
  done
}
main() {
  local s
  for s in ${VP_STAGES}; do
    case "${s}" in
      pool) stage_pool || return $?;;
      extract) stage_extract || return $?;;
      phyprobe) stage_phyprobe || return $?;;
      table) run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.table --db100 "${DB100}" --exp "${EXP}" --dbs "${DBS_CSV}" --proxies "${VP_PROXIES}" --n_perm "${VP_N_PERM}" ${VP_PREREG:+--prereg "${VP_PREREG}"} || return $?;;
      grid) run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.grid --db100 "${DB100}" --exp "${EXP}" --dbs "${DBS_CSV}" --proxies "${VP_PROXIES}" --frac "${VP_FRAC}" || return $?;;
      *) echo "[vjepa_proxy] 모르는 stage: ${s}" >&2; return 2;;
    esac
  done
}
run_locked true || exit $?
main; rc=$?
echo "[Done] vjepa_proxy_beats_wmreward rc=${rc} → ${EXP}/results/proxy_pc_table.md"; exit ${rc}
