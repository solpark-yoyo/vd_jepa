#!/bin/bash
# PGML (baseline) 논문 Table 5 (Wan2.1 LoRA, PhyGenBench) 의 트렌드가 작은 규모에서도 나오는가 (사용자 2026-11-29)
# =====================================================================================================
# 실험 목표: 논문 (Xue et al., ICML 2026) Table 5 — No motion loss < Full, 그리고 w/o translation·rotation·scaling 이 Full 보다 낮은 순서 — 를
#           Wan2.1-T2V-1.3B LoRA·OpenVid clip 수백 개·PhyGenBench 로 작게 재현. 논문 설정 (Table 9·App. A.8) 은 그대로 두고 규모만 줄임.
# 논문 값 그대로: λ = 0.1·(1 − t/T) (--lambda_mode sched --lambda0 0.1), τ 0.1, ϱ 0.3, K=16 window (latent T ≥ 12 가 되게 학습 61 frame → latent 16),
#           cosine LR 2e-5 (--lr_sched cosine), x̂0 (latent) 에 loss, FP32 spectral.
# 논문과 다른 것 (실험 축소 외): scaling loss 의 u_min 0.02 (논문 식 0; 정지·이동 영상의 1/|·| gradient 폭주 방지, 주제 A 사용자 결정 2026-11-04, motion.py SCALE_U_MIN).
# 줄인 것: 14B → 1.3B, OpenVID-1M 4 epoch → OpenVid train_64k 의 N_CLIPS clip × EPOCHS, 해상도 256×448, NFE 20, PhyGenBench PG_N prompt (domain 균등).
# arm:     no_lora (바탕) · no_motion (code base = FM 만) · full (pgml_loss) · wo_trans · wo_rot · wo_scale (pgml_wo_*) · lpmc (ours, ours_trans_loss; 2026-11-29 사용자 추가)
# Table 6: 같은 PhyGenBench 생성 영상에 EvalCrafter VQA_A·VQA_T·IS·SD-Score·Visual Quality (physbench/evalcrafter_t6.py; 논문은 Table 6 의 prompt 를 밝히지 않음).
# 평가:    PhyGenBench PhyGenEval 오픈 경로 (GPT-4o 없음; 논문은 _average) · LLaVA 질문은 자기 description (--llava_desc fixed).
# 판정 기준 (미리 정함): pgml_table5.json trend_checks (7 개 모두 있을 때만) — Full Avg > No motion loss Avg, Full Avg ≥ 각 w/o Avg,
#           w/o translation 이 Mechanics·w/o rotation 이 Optics·w/o scaling 이 Thermal 에서 Full 보다 낮음. 모두 맞으면 '트렌드 일치'.
#           차이의 prompt bootstrap 95% CI 도 같이 적음 (작은 규모라 CI 가 0 을 넘을 수 있음).
# 결과:    workdir/_analysis/physical_aware/pgml_components_match_paper_table5/<TAG>/{record/{train_clips.csv,pgb/,<arm>/{train_log,probe_log}},
#           results/<arm>/ (LoRA·영상), eval/<arm>/ (phygenbench.json), eval/pgml_table5.{json,csv,md}}; 학습 latent = …/_data/<data 이름>
# Run:     GPU=2 bash shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh   (끊기면 같은 명령; 끝난 step·영상·점수는 건너뜀)
#          값: ARMS="no_lora no_motion full wo_trans wo_rot wo_scale" N_CLIPS=800 EPOCHS=1 LR=2e-5 RANK=16 T=61 PG_N=160 NFE=20 GEN_T=81 STAGES="data train gen eval table"
# Detach:  DETACH=1 …     Dry-run: DRY_RUN=1 …
# Env:     A6000 48 GB, conda env vd (+ PhyGenBench 평가 env phygen·phygen_iv2: PGB_PY·PGB_IV2_PY 또는 CONDA_ROOT/envs), GPU 하나 (GPU=<번호>)
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+$ ]] || { echo "[pgml_repro] GPU=<번호 하나> 를 주세요 (예 GPU=2)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh" || exit 2
# 1. [Parser]
ARMS="${ARMS:-no_lora no_motion full wo_trans wo_rot wo_scale lpmc}"; STAGES="${STAGES:-data train gen eval table}"; EVALS="${EVALS:-pgb ec}"
N_CLIPS="${N_CLIPS:-800}"; EPOCHS="${EPOCHS:-1}"; LR="${LR:-2e-5}"; RANK="${RANK:-16}"; SEED="${SEED:-0}"; LAM0="${LAM0:-0.1}"
H="${H:-256}"; W="${W:-448}"; T="${T:-61}"; GEN_T="${GEN_T:-81}"; NFE="${NFE:-20}"; PG_N="${PG_N:-160}"; EVAL_SEED="${EVAL_SEED:-42}"
GEN_BATCH=1;   # 생성 batch 는 1 로 고정 (gen.py 지문에 batch 가 없어 섞임 방지; Codex r2)
 PGB_BATCH="${PGB_BATCH:-16}"; PN="${PN:-8}"; PE="${PE:-50}"
for v in N_CLIPS EPOCHS RANK SEED H W T GEN_T NFE PG_N EVAL_SEED GEN_BATCH PGB_BATCH PN PE; do [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "[pgml_repro] ${v} 는 정수: ${!v}" >&2; exit 2; }; done
(( EPOCHS >= 1 )) || { echo "[pgml_repro] EPOCHS ≥ 1" >&2; exit 2; }
(( (T - 1) % 4 == 0 && (T - 1) / 4 + 1 >= 12 )) || { echo "[pgml_repro] T 는 4k+1 이고 latent frame (T−1)/4+1 ≥ 12 (논문 window 12–16; 지금 T=${T})" >&2; exit 2; }
[[ "${LR}" =~ ^[0-9.eE+-]+$ && "${LAM0}" =~ ^[0-9.eE+-]+$ ]] || { echo "[pgml_repro] LR·LAM0 는 숫자" >&2; exit 2; }
WAN="${WAN:-${ROOT}/ckpt/original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers}"
TAG="${TAG:-clips=${N_CLIPS}_ep=${EPOCHS}_lr=${LR}cos_r=${RANK}_T=${T}_lam=${LAM0}_pg=${PG_N}_seed=${SEED}}"
[[ "${TAG}" =~ ^[A-Za-z0-9._=+-]+$ && "${TAG}" != . && "${TAG}" != .. ]] || { echo "[pgml_repro] TAG 는 영문·숫자·._=+- 만: ${TAG}" >&2; exit 2; }
BASE_DIR="$(wd_analysis "${TODO_ID}")/${TAG}" || exit 2
DATA="$(wd_analysis "${TODO_ID}")/_data/wan21_${H}x${W}_T=${T}_clips=${N_CLIPS}_seed=${SEED}"
REC="${BASE_DIR}/record"; LOGF="${REC}/log/run_$(date +%y%m%d_%H%M%S).log"
loss_of() { case "$1" in no_motion) echo base;; full) echo pgml_loss;; wo_trans) echo pgml_wo_trans;; wo_rot) echo pgml_wo_rot;; wo_scale) echo pgml_wo_scale;; lpmc) echo ours_trans_loss;; no_lora) echo "";; *) return 1;; esac; }
for arm in ${ARMS}; do loss_of "${arm}" > /dev/null || { echo "[pgml_repro] arm 은 no_lora no_motion full wo_trans wo_rot wo_scale lpmc: ${arm}" >&2; exit 2; }; done
for s in ${STAGES}; do case " data train gen eval table " in *" ${s} "*) ;; *) echo "[pgml_repro] STAGES 는 data train gen eval table: ${s}" >&2; exit 2;; esac; done
has() { [[ " ${STAGES} " == *" $1 "* ]]; }
for e in ${EVALS}; do case "${e}" in pgb|ec) ;; *) echo "[pgml_repro] EVALS 는 pgb ec: ${e}" >&2; exit 2;; esac; done
hase() { [[ " ${EVALS} " == *" $1 "* ]]; }
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "$(dirname "${LOGF}")"; detach_if_requested "${TODO_ID}" "${LOGF}" "$@"; fi
[[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "$(dirname "${LOGF}")"
r() { if [[ "${DRY_RUN:-0}" == 1 ]]; then run_cmd "$@"; else echo "+ $*" >> "${LOGF}"; ( cd "${ROOT}" && "$@" ) 2>&1 | tee -a "${LOGF}"; fi; }
die() { echo "[pgml_repro] $*" | tee -a "${LOGF}" >&2; exit 1; }
# 학습 code 지문 (Codex r2): loss·학습 code 가 바뀌면 같은 TAG 의 옛 LoRA·resume 을 이어 쓰지 않게 멈춤 (FORCE_CODE=1 이면 새 지문으로 덮어씀)
CODE_SHA="$(cd "${ROOT}" && cat utils_local/lora_train/train.py utils_local/lora_train/backbone.py utils_local/lora_train/losses/motion.py utils_local/lora_train/losses/base.py \
  utils_local/physical_aware/b14_pgml_full.py utils_local/physical_aware/b5_losses.py | sha256sum | cut -c1-16)"
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p "${REC}"
  if [[ -s "${REC}/code_sha.txt" && "$(cat "${REC}/code_sha.txt")" != "${CODE_SHA}" && "${FORCE_CODE:-0}" != 1 ]]; then
    echo "[pgml_repro] 학습 code 가 ${REC} 를 만든 때와 다름 (${CODE_SHA} ≠ $(cat "${REC}/code_sha.txt")) → 다른 TAG 로, 또는 FORCE_CODE=1" >&2; exit 2
  fi
  [[ -f "${REC}/code_sha.txt" && "$(cat "${REC}/code_sha.txt")" == "${CODE_SHA}" ]] || { echo "${CODE_SHA}" > "${REC}/code_sha.txt.$$"; mv -f "${REC}/code_sha.txt.$$" "${REC}/code_sha.txt"; }   # 같으면 다시 쓰지 않음 (GPU 둘이 동시에 읽을 때 빈 파일을 보지 않게), 쓸 때는 rename
fi
# 2. [Run]
if has data; then
  r "${PY}" -m utils_local.physical_aware.pgml_repro clips --meta datasets/openvid/OpenVid-1M.csv --video_dir datasets/openvid/train_64k --root "${ROOT}" \
     --min_frames "${T}" --n "${N_CLIPS}" --seed "${SEED}" --out "${DATA}.clips.csv" || die "clip 목록 실패"
  r "${PY}" -m utils_local.jepa_reward.aux_data --ckpt "${WAN}" --backbone wan21 --clips "${DATA}.clips.csv" --root "${ROOT}" --out "${DATA}" \
     --H "${H}" --W "${W}" --T "${T}" || die "학습 latent 실패 (같은 명령으로 이어서)"
  r "${PY}" -m utils_local.physical_aware.pgml_repro prompts --bench examples/assets/physical_aware/phygenbench/full.csv --n "${PG_N}" --seed "${SEED}" --out_dir "${REC}/pgb" || die "prompt 실패"
fi
for arm in ${ARMS}; do
  loss="$(loss_of "${arm}")"; L="${BASE_DIR}/results/${arm}/lora"; G="${BASE_DIR}/results/${arm}/pgb"
  if [[ -n "${loss}" ]] && has train; then
    r "${PY}" -m utils_local.lora_train.train --backbone wan21 --loss "${loss}" --ckpt "${WAN}" --data "${DATA}" --out "${L}" --log_dir "${REC}/${arm}" \
       --expect_clips "${DATA}.clips.csv" --expect_n "${N_CLIPS}" --lazy_data 1 --epochs "${EPOCHS}" --batch_size 1 --lr "${LR}" --lr_sched cosine --rank "${RANK}" --seed "${SEED}" \
       $( [[ "${loss}" != base ]] && echo "--lambda_mode sched --lambda0 ${LAM0} --motion_ref 0" ) \
       --probe_n "${PN}" --probe_sigmas 0.3,0.5,0.7 --probe_every "${PE}" --probe_batch 4 || die "${arm} 학습 실패 (같은 명령으로 이어서)"
  fi
  if has gen; then
    LA=(); [[ -n "${loss}" ]] && LA=(--lora "${L}/lora.safetensors" --rank "${RANK}")
    r env PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True "${PY}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --backbone wan21 --prompts "${REC}/pgb/prompts.csv" \
       --n_seeds 1 --seed0 "${EVAL_SEED}" --out "${G}" --H "${H}" --W "${W}" --T "${GEN_T}" --nfe "${NFE}" --batch_size "${GEN_BATCH}" "${LA[@]}" \
       || die "${arm} 생성 실패 (같은 명령으로 이어서)"
    r "${PY}" -m utils_local.physical_aware.pgml_repro captions --gen_dir "${G}" --out "${REC}/${arm}/pgb_captions.csv" || die "${arm} captions 실패"
  fi
  if has eval && hase ec; then
    r "${PY}" -m utils_local.physbench.evalcrafter_t6 --videos "${G}/videos" --captions "${REC}/${arm}/pgb_captions.csv" --eval_dir "${BASE_DIR}/eval/${arm}" \
       --record_dir "${REC}/${arm}/evalcrafter" --sd_cache "${REC}/sdxl_imgs" || die "${arm} EvalCrafter 평가 실패 (같은 명령으로 이어서)"
  fi
  if has eval && hase pgb; then
    r "${PY}" -m utils_local.physbench.phygenbench_eval --videos "${G}/videos" --captions "${REC}/${arm}/pgb_captions.csv" \
       --eval_dir "${BASE_DIR}/eval/${arm}" --record_dir "${REC}/${arm}/phygenbench" --batch_size "${PGB_BATCH}" --llava_desc fixed || die "${arm} PhyGenBench 평가 실패 (같은 명령으로 이어서)"
  fi
done
if has table && ! hase pgb; then echo "[pgml_repro] 표는 PhyGenBench 결과가 있어야 함 (EVALS 에 pgb) → 건너뜀"; fi
if has table && hase pgb; then
  TA=(); for arm in ${ARMS}; do TA+=(--arm "${arm}=${BASE_DIR}/eval/${arm}"); done
  r "${PY}" -m utils_local.physical_aware.pgml_repro table "${TA[@]}" --ref no_motion --prompts "${REC}/pgb/prompts.csv" --out_dir "${BASE_DIR}/eval" || die "표 실패"
fi
echo "[Done] pgml_components_match_paper_table5 → ${BASE_DIR}/eval/pgml_table5.md"; [[ "${DRY_RUN:-0}" == 1 ]] || echo "[Done]" >> "${LOGF}"
