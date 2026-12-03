#!/bin/bash
# Qwen2.5-VL-3B 물리 judge (PhyCo 식 LoRA, r = ζ_yes − ζ_no) 가 human PC 를 따라가는가 — [phyco] S0 (GT [아이디어] idea1 phyco, 2026-11-29)
# =====================================================================================================
# 실험 목표: VLM judge 를 physics-rich data (VideoPhy-2 train human label · PhyCo-Sim 시뮬레이션 + 시간 섭동 음성 · WISA-80K 실영상) 로
#            LoRA 학습하면 held-out 에서 zero-shot 보다 (a) PC Yes/No acc·AUC, (b) human PC 와 Spearman ρ 가 오르는가. S2 (미분 reward) 의 reward 로 씀.
# 판정 기준: 예 = 학습 judge 의 vp2/pc AUC 95% CI 하한 > zero-shot AUC, 그리고 ρ(r, human PC) > 0 (bootstrap 95% CI 가 0 을 넘음).
# Datasets:  datasets/phyco/{videophy2_train, phyco_kubric, wisa80k(+_videos)} (받기: research_log/phyco/PLAN_261129.md), split = group hash (eval 10 %).
# 방법:      prep (압축 풀기, CPU) → data (items.jsonl, CPU) → zs (zero-shot 점수, GPU) → train (judge LoRA, GPU) → eval (학습 judge 점수, GPU)
# 결과:      항목 workdir/_analysis/physical_aware/phyco_judge/_data/<data source tag>/items.jsonl (평가 split 은 학습 source 와 무관하게 같음)
#            workdir/_analysis/physical_aware/phyco_judge/<학습 source tag>/{eval/{zeroshot,<hp>}, record/train/<hp>}
#            LoRA = ckpt/lora_ckpt/ours/Qwen2.5-VL-3B-Instruct/phyco_judge/<data tag>/<hp>/seed=<S>/adapter  (data tag = 쓴 source, 예 vp2+phyco+wisa)
# Run:       GPU=2 bash shells/online/exp_add/phyco_judge/vlm_judge_tracks_human_pc.sh           (ROOT 에서; 끊기면 같은 명령으로 이어서)
#            두 GPU: GPU=2,3 PJ_NUM_GPUS=2 …  (결과는 N=1 과 같음)   Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …
#            source 바꾸기 (예 VideoPhy-2 없이 = 평가기와 독립인 judge): PJ_SOURCES=phyco,wisa …   단계만: PJ_STAGES="data zs" …
# Env:       A6000 48 GB, conda env vd. 서버 규칙: GPU2·3 만, YIELD_GPU=0 GPU_WAIT=0. 값: 16 frame 252×448, LoRA r 64, lr 1e-4, step 1000, batch 8 (micro 2).
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
# 1. [Parser]
PJ_STAGES="${PJ_STAGES:-prep data zs train eval verdict}"; PJ_SOURCES="${PJ_SOURCES:-vp2,phyco,wisa}"   # 학습 source
PJ_DATA_SOURCES="${PJ_DATA_SOURCES:-vp2,phyco,wisa}"   # 항목 (학습+평가) source: 학습 source 를 줄여도 VP2 평가 항목은 남게 따로 둠
PJ_NUM_GPUS="${PJ_NUM_GPUS:-1}"; PJ_STEPS="${PJ_STEPS:-1000}"; PJ_BS="${PJ_BS:-8}"; PJ_MICRO="${PJ_MICRO:-2}"; PJ_LR="${PJ_LR:-1e-4}"
PJ_RANK="${PJ_RANK:-64}"; PJ_SEED="${PJ_SEED:-0}"; PJ_EVAL_BS="${PJ_EVAL_BS:-4}"; PJ_KINDS="${PJ_KINDS:-pc,rule,prop}"
PJ_PHYCO_PER_SCEN="${PJ_PHYCO_PER_SCEN:-2000}"; PJ_EVAL_LIMIT="${PJ_EVAL_LIMIT:-0}"
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0; unset SHARD_ID NUM_SHARDS NUM_GPUS
for v in PJ_NUM_GPUS PJ_STEPS PJ_BS PJ_MICRO PJ_RANK PJ_EVAL_BS; do [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "[phyco_judge] ${v} 는 양의 정수" >&2; exit 2; }; done
if [[ " ${PJ_STAGES} " =~ \ (zs|train|eval)\  ]]; then
  [[ "${GPU:-}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[phyco_judge] GPU=<번호 또는 쉼표 목록> (A6000: 2 · 3 · 2,3)" >&2; exit 2; }
  IFS=',' read -r -a _gl <<< "${GPU}"
  for g in "${_gl[@]}"; do [[ "${g}" == 2 || "${g}" == 3 ]] || { echo "[phyco_judge] 이 서버는 GPU 2·3 만 (GPU=${GPU})" >&2; exit 2; }; done
  (( PJ_NUM_GPUS <= ${#_gl[@]} )) || { echo "[phyco_judge] PJ_NUM_GPUS=${PJ_NUM_GPUS} > GPU 목록 ${#_gl[@]}" >&2; exit 2; }
  GPU="$(IFS=,; echo "${_gl[*]:0:${PJ_NUM_GPUS}}")"; export CUDA_VISIBLE_DEVICES="${GPU}"
fi
QCK="${ROOT}/ckpt/original_ckpt/ours/Qwen2.5-VL-3B-Instruct"
TAG="$(echo "${PJ_SOURCES}" | tr ',' '+')"; [[ "${TAG}" =~ ^[a-z0-9+]+$ ]] || { echo "[phyco_judge] PJ_SOURCES: ${PJ_SOURCES}" >&2; exit 2; }
DTAG="$(echo "${PJ_DATA_SOURCES}" | tr ',' '+')"; [[ "${DTAG}" =~ ^[a-z0-9+]+$ ]] || { echo "[phyco_judge] PJ_DATA_SOURCES: ${PJ_DATA_SOURCES}" >&2; exit 2; }
for s_ in ${PJ_SOURCES//,/ }; do [[ ",${PJ_DATA_SOURCES}," == *",${s_},"* ]] || { echo "[phyco_judge] 학습 source ${s_} 가 PJ_DATA_SOURCES 에 없음" >&2; exit 2; }; done
HP="steps=${PJ_STEPS}/lr=${PJ_LR}/rank=${PJ_RANK}/batch=${PJ_BS}/kinds=$(echo "${PJ_KINDS}" | tr ',' '+')"
E="${ROOT}/workdir/_analysis/physical_aware/phyco_judge/${TAG}"
DATA="${ROOT}/workdir/_analysis/physical_aware/phyco_judge/_data/${DTAG}"; CACHE="${ROOT}/workdir/_analysis/physical_aware/phyco_judge/_frame_cache/16x252x448"
LORA="${ROOT}/ckpt/lora_ckpt/ours/Qwen2.5-VL-3B-Instruct/phyco_judge/${TAG}/${HP}/seed=${PJ_SEED}"
EVN=$([[ "${PJ_EVAL_LIMIT}" == 0 ]] && echo all || echo "first${PJ_EVAL_LIMIT}")   # 평가 규모가 다르면 폴더를 나눔
LOG="${E}/record/log/vlm_judge_tracks_human_pc.log"
detach_if_requested vlm_judge_tracks_human_pc "${LOG}"
echo "[phyco_judge] $(date '+%F %T') stages='${PJ_STAGES}' sources=${PJ_SOURCES} gpu=${GPU:-none} num_gpus=${PJ_NUM_GPUS} hp=${HP} exp=${E}"
# 2. [Run]
lock_gpus() {   # GPU 마다 lock (다른 실행과 겹치지 않게)
  [[ "${DRY_RUN}" == 1 || -z "${GPU:-}" ]] && return 0
  mkdir -p "${ROOT}/workdir/online/_locks"; local fd=9 g
  IFS=',' read -r -a _gl <<< "${GPU}"
  for g in "${_gl[@]}"; do eval "exec ${fd}> \"${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock\""; flock -n ${fd} || { echo "[phyco_judge] GPU ${g} lock 을 다른 실행이 쥠" >&2; return 2; }; fd=$((fd + 1)); done
}
lock_gpus || exit 2
for st in ${PJ_STAGES}; do
  case "${st}" in
    prep)  run_cmd "${PY}" -m utils_local.phyco.prep_data --root "${ROOT}/datasets/phyco" --what "${PJ_DATA_SOURCES}" || exit $? ;;
    data)  # --force: 받은 data 가 늘었으면 새로 만듦 (결정적이라 같은 입력이면 같은 items → judge_train 의 items_sha 가 같아 이어 하기 가능;
           #          입력이 바뀌었으면 items_sha 가 달라 judge_train 이 섞지 않고 멈춤)
           run_cmd "${PY}" -m utils_local.phyco.judge_data --data_root "${ROOT}/datasets/phyco" --out "${DATA}" --sources "${PJ_DATA_SOURCES}" \
             --phyco_per_scen "${PJ_PHYCO_PER_SCEN}" --force || exit $? ;;
    zs)    run_cmd "${PY}" -m utils_local.phyco.judge_eval --ckpt "${QCK}" --items "${DATA}/items.jsonl" --split eval --out "${E}/eval/zeroshot/${EVN}" \
             --cache "${CACHE}" --batch_size "${PJ_EVAL_BS}" --limit "${PJ_EVAL_LIMIT}" --num_gpus "${PJ_NUM_GPUS}" || exit $? ;;
    train) run_cmd "${PY}" -m utils_local.phyco.judge_train --ckpt "${QCK}" --items "${DATA}/items.jsonl" --out "${LORA}" --record "${E}/record/train/${HP}/seed=${PJ_SEED}" \
             --cache "${CACHE}" --sources "${PJ_SOURCES}" --kinds "${PJ_KINDS}" --steps "${PJ_STEPS}" --batch_size "${PJ_BS}" --micro_bs "${PJ_MICRO}" \
             --lr "${PJ_LR}" --rank "${PJ_RANK}" --seed "${PJ_SEED}" --num_gpus "${PJ_NUM_GPUS}" || exit $? ;;
    eval)  run_cmd "${PY}" -m utils_local.phyco.judge_eval --ckpt "${QCK}" --lora "${LORA}/adapter" --items "${DATA}/items.jsonl" --split eval \
             --out "${E}/eval/${HP}/seed=${PJ_SEED}/${EVN}" --cache "${CACHE}" --batch_size "${PJ_EVAL_BS}" --limit "${PJ_EVAL_LIMIT}" --num_gpus "${PJ_NUM_GPUS}" || exit $? ;;
    verdict)   # 머리말 판정: 학습 vp2/pc AUC CI 하한 > zero-shot AUC 그리고 ρ CI 하한 > 0 (지표가 없으면 판정 불가로 rc 3)
      run_cmd "${PY}" - "${E}/eval/zeroshot/${EVN}/metrics.json" "${E}/eval/${HP}/seed=${PJ_SEED}/${EVN}/metrics.json" "${E}/eval/${HP}/seed=${PJ_SEED}/${EVN}/verdict.json" <<'PY' || exit $?
import json, sys
z, t = (json.load(open(p)) for p in sys.argv[1:3])
za, ta = (z.get("vp2/pc") or {}).get("auc"), (t.get("vp2/pc") or {})
rho = t.get("vp2/pc_spearman_all") or {}
if za is None or ta.get("auc_ci") in (None, [None, None]) or rho.get("rho_ci") in (None, [None, None]):
    print("[verdict] 판정 불가 (지표 없음)"); sys.exit(3)
ok = ta["auc_ci"][0] > za and rho["rho_ci"][0] > 0
v = {"zeroshot_auc": za, "trained_auc": ta["auc"], "trained_auc_ci": ta["auc_ci"], "rho": rho["rho"], "rho_ci": rho["rho_ci"], "verdict": "예" if ok else "아니오"}
json.dump(v, open(sys.argv[3], "w"), indent=1, ensure_ascii=False); print("[verdict]", json.dumps(v, ensure_ascii=False))
PY
      ;;
    *) echo "[phyco_judge] 모르는 단계: ${st}" >&2; exit 2 ;;
  esac
done
echo "[Done] vlm_judge_tracks_human_pc $(date '+%F %T') → ${E}"
