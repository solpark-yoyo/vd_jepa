#!/bin/bash
# physics-rich data SFT + VLM judge reward 미분 최적화 (PhyCo 식) 가 Wan2.2 의 물리 타당성을 올리는가 — [phyco] S1·S2 (GT [아이디어] idea1 phyco, 2026-11-29)
# =====================================================================================================
# 실험 목표: Wan2.2-TI2V-5B 에 (S1) PhyCo-Sim (물성 문장 caption) + WISA-80K 로 base flow-matching LoRA SFT, (S2) 그 LoRA 에서 시작해
#            물리 judge (S0, vlm_judge_tracks_human_pc.sh) 의 r = ζ_yes − ζ_no 를 DRaFT-1 로 미분 최적화 (L = −Σ w log σ(r)) 하면
#            VideoPhy·VideoPhy-2 의 PC 가 base 보다 오르는가 (SA 는 유지).
# 판정 기준: 예 = sft_draft arm 의 VideoPhy-2 PC 평균 − base > 0 (짝 bootstrap 95% CI 하한 > 0) 이고 VideoPhy SA 차이 CI 가 −0.05 위.
#            보조: sft 만 (S1) 과 draft 만 (S2, SFT 없이) 의 기여 분리. reward hacking 점검 = judge 점수가 오르는 만큼 VideoPhy-2 가 오르는지.
# Datasets:  학습 = datasets/phyco/{phyco_kubric, wisa80k_videos} (prep_data), S2 prompt = VideoPhy-2 train caption (평가 prompt 와 겹치지 않음).
#            평가 = VideoPhy prompt (EVAL_SET=vpfirst<N>, 기본 vpfirst10) × seed EVAL_SEED, 480×832×97, NFE 50 (main table 과 같은 생성 설정).
# 방법:      sft_clips → sft_lat (aux_data, GPU) → sft (lora_train --loss base, GPU) → draft (draft_vlm --init_lora sft, GPU)
#            → arm 마다 gen (jepa_reward.gen --lora) → videophy · videophy2 → table (arm_eval; 짝 차이 CI·부호 p)
# 결과:      LoRA: ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{phyco_sft,phyco_draft}/<hp>/seed=S/
#            평가: workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/phyco/<arm>/<hp>/{results,eval,record}/<setting>/, 표 …/phyco/_tables/<setting>/
# Run:       GPU=2 bash shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh     (끊기면 같은 명령으로 이어서)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: PC_STAGES="draft gen eval judge table" …   arm: PC_ARMS="base sft sft_draft draft" …
# Env:       A6000 48 GB, conda env vd. 서버 규칙: GPU2·3 만, YIELD_GPU=0 GPU_WAIT=0. 학습 해상도 256×448 (SFT T=33, DRaFT T=33) — 평가 해상도와 다름 (LoRA 이전).
#            judge LoRA = PC_JUDGE (기본 S0 의 vp2+phyco+wisa 판).
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
# 1. [Parser]
PC_STAGES="${PC_STAGES:-sft_clips sft_lat sft draft gen eval judge table}"; PC_ARMS="${PC_ARMS:-base sft sft_draft}"
PC_SFT_SOURCES="${PC_SFT_SOURCES:-phyco,wisa}"; PC_SFT_STEPS="${PC_SFT_STEPS:-2000}"; PC_SFT_LR="${PC_SFT_LR:-1e-4}"; PC_RANK="${PC_RANK:-16}"
PC_SFT_H="${PC_SFT_H:-256}"; PC_SFT_W="${PC_SFT_W:-448}"; PC_SFT_T="${PC_SFT_T:-33}"; PC_SEED="${PC_SEED:-0}"
PC_DR_STEPS="${PC_DR_STEPS:-200}"; PC_DR_LR="${PC_DR_LR:-5e-5}"; PC_DR_BS="${PC_DR_BS:-4}"; PC_DR_NFE="${PC_DR_NFE:-20}"; PC_W_SA="${PC_W_SA:-0.5}"
PC_DR_PROMPTS="${PC_DR_PROMPTS:-200}"
EVAL_SET="${EVAL_SET:-vpfirst10}"; EVAL_SEED="${EVAL_SEED:-0}"; EVAL_H="${EVAL_H:-480}"; EVAL_W="${EVAL_W:-832}"; EVAL_T="${EVAL_T:-97}"; EVAL_NFE="${EVAL_NFE:-50}"
VP_BATCH="${VP_BATCH:-4}"
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
export PYTHONDONTWRITEBYTECODE=1 YIELD_GPU=0 GPU_WAIT=0; unset SHARD_ID NUM_SHARDS NUM_GPUS
for v in PC_SFT_STEPS PC_RANK PC_DR_STEPS PC_DR_BS PC_DR_NFE PC_DR_PROMPTS EVAL_NFE VP_BATCH; do [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "[phyco] ${v} 는 양의 정수" >&2; exit 2; }; done
[[ "${EVAL_SET}" =~ ^vpfirst[1-9][0-9]*$ ]] || { echo "[phyco] EVAL_SET 은 vpfirst<N>: ${EVAL_SET}" >&2; exit 2; }
if [[ " ${PC_STAGES} " =~ \ (sft_lat|sft|draft|gen|eval|judge)\  ]]; then
  [[ "${GPU:-}" == 2 || "${GPU:-}" == 3 ]] || { echo "[phyco] GPU=2 또는 3 (이 서버는 GPU 2·3 만)" >&2; exit 2; }
  export CUDA_VISIBLE_DEVICES="${GPU}"
fi
WAN="${ROOT}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers"; QCK="${ROOT}/ckpt/original_ckpt/ours/Qwen2.5-VL-3B-Instruct"
PC_JUDGE="${PC_JUDGE:-${ROOT}/ckpt/lora_ckpt/ours/Qwen2.5-VL-3B-Instruct/phyco_judge/vp2+phyco+wisa/steps=1000/lr=1e-4/rank=64/batch=8/kinds=pc+rule+prop/seed=0/adapter}"
VP1="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics"; VP2="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto"
source "${ROOT}/shells/others/_paths.sh" || exit 2
N_EVAL="${EVAL_SET#vpfirst}"; PROMPTS_ALL="$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt"   # main table 과 같은 VideoPhy prompt 목록
N_ALL="$(grep -cv '^[[:space:]]*\(#\|$\)' "${PROMPTS_ALL}")" || exit 2
(( N_EVAL <= N_ALL )) || { echo "[phyco] EVAL_SET=${EVAL_SET}: prompt 는 ${N_ALL} 개뿐" >&2; exit 2; }
STAG="$(echo "${PC_SFT_SOURCES}" | tr ',' '+')"
SFT_HP="src=${STAG}/res=${PC_SFT_H}x${PC_SFT_W}x${PC_SFT_T}/steps=${PC_SFT_STEPS}/lr=${PC_SFT_LR}/rank=${PC_RANK}"
JTAG="$(echo "${PC_JUDGE}" | sed -n 's#.*/phyco_judge/\([^/]*\)/.*#\1#p')"; JTAG="${JTAG:-custom}"
if [[ -f "${PC_JUDGE}/adapter_config.json" ]] && ls "${PC_JUDGE}"/adapter_model.* > /dev/null 2>&1; then
  JFP="$(cat "${PC_JUDGE}/adapter_config.json" "${PC_JUDGE}"/adapter_model.* | sha256sum | cut -c1-8)" || exit 2      # judge 지문 (설정 + 가중치 전체)
elif [[ " ${PC_STAGES} " =~ \ (draft|judge)\  && "${DRY_RUN}" != 1 ]]; then echo "[phyco] judge adapter 없음: ${PC_JUDGE} (S0 를 먼저)" >&2; exit 2
else JFP=pending; fi
DR_HP="judge=${JTAG}_${JFP}/prompts=${PC_DR_PROMPTS}/steps=${PC_DR_STEPS}/lr=${PC_DR_LR}/batch=${PC_DR_BS}/nfe=${PC_DR_NFE}/wsa=${PC_W_SA}/rank=${PC_RANK}"
LC="${ROOT}/ckpt/lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers"
SFT_LORA="${LC}/phyco_sft/${SFT_HP}/seed=${PC_SEED}"; DR_LORA="${LC}/phyco_draft/${SFT_HP}/${DR_HP}/seed=${PC_SEED}"; DR0_LORA="${LC}/phyco_draft/nosft/${DR_HP}/seed=${PC_SEED}"
W="${ROOT}/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/phyco"
SETTING="${EVAL_SET}_seed${EVAL_SEED}_${EVAL_H}x${EVAL_W}x${EVAL_T}_nfe${EVAL_NFE}"
DATA="${W}/_data"; LAT="${DATA}/sft_latents/${STAG}_${PC_SFT_H}x${PC_SFT_W}x${PC_SFT_T}"
LOG="${W}/_runs/vlm_reward_lora_improves_phys/record/log/run.log"
declare -A ADIR=([base]="${W}/base" [sft]="${W}/sft/${SFT_HP}/seed=${PC_SEED}" [sft_draft]="${W}/sft_draft/${SFT_HP}/${DR_HP}/seed=${PC_SEED}"
                 [draft]="${W}/draft/${DR_HP}/seed=${PC_SEED}")
declare -A ALORA=([base]="" [sft]="${SFT_LORA}/lora.safetensors" [sft_draft]="${DR_LORA}/lora.safetensors" [draft]="${DR0_LORA}/lora.safetensors")
for arm in ${PC_ARMS}; do [[ -n "${ADIR[${arm}]+x}" ]] || { echo "[phyco] 모르는 arm: ${arm}" >&2; exit 2; }; done
detach_if_requested vlm_reward_lora_improves_phys "${LOG}"
echo "[phyco] $(date '+%F %T') stages='${PC_STAGES}' arms='${PC_ARMS}' gpu=${GPU:-none} sft=${SFT_HP} draft=${DR_HP} eval=${SETTING}"
# 2. [Run]
if [[ "${DRY_RUN}" != 1 && -n "${GPU:-}" ]]; then
  mkdir -p "${ROOT}/workdir/online/_locks"; exec 9> "${ROOT}/workdir/online/_locks/a6000_gpu${GPU}.lock"
  flock -n 9 || { echo "[phyco] GPU ${GPU} lock 을 다른 실행이 쥠" >&2; exit 2; }
fi
mkdir_r() { [[ "${DRY_RUN}" == 1 ]] || mkdir -p "$@"; }
for st in ${PC_STAGES}; do
  case "${st}" in
    sft_clips) mkdir_r "${DATA}"
      run_cmd "${PY}" -m utils_local.phyco.sft_clips --root "${ROOT}/datasets/phyco" --sources "${PC_SFT_SOURCES}" --out "${DATA}/sft_clips_${STAG}.csv" || exit $? ;;
    sft_lat)
      run_cmd "${PY}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" --clips "${DATA}/sft_clips_${STAG}.csv" --root / --out "${LAT}" \
        --H "${PC_SFT_H}" --W "${PC_SFT_W}" --T "${PC_SFT_T}" || exit $? ;;
    sft)
      run_cmd "${PY}" -m utils_local.lora_train.train --loss base --ckpt "${WAN}" --data "${LAT}" --lazy_data 1 --out "${SFT_LORA}" \
        --expect_clips "${DATA}/sft_clips_${STAG}.csv" \
        --log_dir "${W}/sft/${SFT_HP}/seed=${PC_SEED}/record/train" --steps "${PC_SFT_STEPS}" --batch_size 1 --lr "${PC_SFT_LR}" --rank "${PC_RANK}" --seed "${PC_SEED}" || exit $? ;;
    draft)   # S2 prompt = VideoPhy-2 train caption 앞 PC_DR_PROMPTS 개 (중복 제거, 결정적)
      run_cmd "${PY}" - "${ROOT}/datasets/phyco/videophy2_train/videophy2_training.csv" "${PC_DR_PROMPTS}" "${DATA}/draft_prompts_${PC_DR_PROMPTS}.csv" <<'PY' || exit $?
import csv, hashlib, os, sys
rows = list(csv.DictReader(open(sys.argv[1], newline="", encoding="utf-8")))
caps = sorted({r["caption"].strip() for r in rows if r["caption"].strip()}, key=lambda c: hashlib.sha256(c.encode()).hexdigest())[:int(sys.argv[2])]
os.makedirs(os.path.dirname(sys.argv[3]), exist_ok=True)
with open(sys.argv[3] + ".tmp", "w", newline="") as f:
    w = csv.writer(f); w.writerow(["id", "prompt"]); [w.writerow([f"d{i:04d}", c]) for i, c in enumerate(caps)]
os.replace(sys.argv[3] + ".tmp", sys.argv[3]); print(f"[draft prompts] {len(caps)} -> {sys.argv[3]}")
PY
      DA=(--ckpt "${WAN}" --judge_ckpt "${QCK}" --judge_lora "${PC_JUDGE}" --prompts "${DATA}/draft_prompts_${PC_DR_PROMPTS}.csv" --steps "${PC_DR_STEPS}"
          --batch_size "${PC_DR_BS}" --lr "${PC_DR_LR}" --rank "${PC_RANK}" --seed "${PC_SEED}" --nfe "${PC_DR_NFE}" --w_sa "${PC_W_SA}" --H 256 --W 448 --T 33)
      if [[ " ${PC_ARMS} " == *" sft_draft "* ]]; then
        run_cmd "${PY}" -m utils_local.phyco.draft_vlm "${DA[@]}" --init_lora "${SFT_LORA}/lora.safetensors" --out "${DR_LORA}" \
          --record "${ADIR[sft_draft]}/record/train" || exit $?
      fi
      if [[ " ${PC_ARMS} " == *" draft "* ]]; then
        run_cmd "${PY}" -m utils_local.phyco.draft_vlm "${DA[@]}" --out "${DR0_LORA}" --record "${ADIR[draft]}/record/train" || exit $?
      fi ;;
    gen)
      for arm in ${PC_ARMS}; do
        M="${ADIR[${arm}]}"; LA=(); [[ -n "${ALORA[${arm}]}" ]] && LA=(--lora "${ALORA[${arm}]}" --rank "${PC_RANK}")
        run_cmd "${PY}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${PROMPTS_ALL}" --limit_prompts "${N_EVAL}" --n_seeds 1 --seed0 "${EVAL_SEED}" \
          --H "${EVAL_H}" --W "${EVAL_W}" --T "${EVAL_T}" --nfe "${EVAL_NFE}" --out "${M}/record/${SETTING}/gen" --videos_dir "${M}/results/${SETTING}" \
          --cpu_offload 0 "${LA[@]}" || exit $?
        run_cmd "${PY}" -m utils_local.phyco.arm_eval captions --list "${M}/record/${SETTING}/gen/list.csv" --out "${M}/record/${SETTING}/captions.csv" || exit $?
      done ;;
    eval)
      for arm in ${PC_ARMS}; do
        M="${ADIR[${arm}]}"
        run_cmd "${PY}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${M}/results/${SETTING}" --captions "${M}/record/${SETTING}/captions.csv" \
          --ckpt "${VP1}" --eval_dir "${M}/eval/physical_aware/videophy/${SETTING}" --record_dir "${M}/record/${SETTING}/videophy" --batch_size "${VP_BATCH}" || exit $?
        run_cmd "${PY}" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${M}/results/${SETTING}" --captions "${M}/record/${SETTING}/captions.csv" \
          --ckpt "${VP2}" --eval_dir "${M}/eval/physical_aware/videophy2/${SETTING}" --record_dir "${M}/record/${SETTING}/videophy" --batch_size "${VP_BATCH}" || exit $?
      done ;;
    judge)   # reward hacking 점검: 평가 영상에 학습 reward (judge r) 를 그대로 잼
      for arm in ${PC_ARMS}; do M="${ADIR[${arm}]}"
        run_cmd "${PY}" -m utils_local.phyco.judge_eval --ckpt "${QCK}" --lora "${PC_JUDGE}" --video_dir "${M}/results/${SETTING}" \
          --out "${M}/eval/physical_aware/phyco_judge/${SETTING}" --cache "${M}/record/${SETTING}/judge_frames" --batch_size "${VP_BATCH}" || exit $?
      done ;;
    table)
      TA=(); JA=(); TK=""; for arm in ${PC_ARMS}; do M="${ADIR[${arm}]}"; TK+="${arm}=${M#${W}/};"
        TA+=(--arm "${arm}=${M}/eval/physical_aware/videophy/${SETTING}/videophy_per_video.csv,${M}/eval/physical_aware/videophy2/${SETTING}/videophy2_per_video.csv")
        JA+=(--judge "${arm}=${M}/eval/physical_aware/phyco_judge/${SETTING}/scores.jsonl"); done
      TH="$(echo -n "${TK}" | sha256sum | cut -c1-10)"   # 표 폴더 = arm 목록 + 각 arm 의 학습 설정·seed 지문 (다른 실험의 표를 덮지 않음; 내용은 table_arms.txt)
      TD="${W}/_tables/${SETTING}/$(echo ${PC_ARMS} | tr ' ' '+')_${TH}"; mkdir_r "${TD}"; [[ "${DRY_RUN}" == 1 ]] || echo "${TK}" | tr ';' '\n' > "${TD}/table_arms.txt"
      run_cmd "${PY}" -m utils_local.phyco.arm_eval table "${TA[@]}" "${JA[@]}" --expect "${ADIR[base]}/record/${SETTING}/captions.csv" --base base --out_dir "${TD}" || exit $? ;;
    *) echo "[phyco] 모르는 단계: ${st}" >&2; exit 2 ;;
  esac
done
echo "[Done] vlm_reward_lora_improves_phys $(date '+%F %T')"
