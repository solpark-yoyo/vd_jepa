#!/bin/bash
# VJS triplet DB (100 prompt × 4 seed) (offline)
# =====================================================================================================
# Exp: `메인 실험` VJS triplet 선호 학습 (2026-11-24): OpenVid 물리 사건 prompt 100 × seed 4 생성 → 정확 VJS → (prompt, chosen = VJS 최고, rejected = 최저) DB + VideoPhy PC·SA·u_mag (검증용)
# 목적: VJS 로 고른 선호 짝 (triplet DB 100) 으로 Flow-DPO 를 하면 Wan2.2-TI2V-5B 의 물리 타당성 (VideoPhy PC) 이 오르는지. GRPO 는 vjs_triplet_grpo.sh (준비만).
# 판정 기준 (미리 정함): 구축 완료 = triplets.jsonl·db_summary.json. VJS chosen 의 PC 가 rejected 보다 높은 비율 (짝 100 중)·이항 p·prompt 안 순열 p 는 결과로 적음 (판정 아님)
# 선행: 없음
# Run:     GPU=3 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_triplet_db_agrees_pc.sh   (multi-GPU: GPU=0,1,2,3 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_triplet_db_agrees_pc.sh --num_gpus 4)   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 값:      shells/offline/physical_aware/_cfg.sh 의 TP_* (env 로 덮어씀)   몸통: shells/others/physical_aware/vjs_triplet_pref_body.sh
# 결과:    DB = workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/vjs_triplets/<DB 이름>/{results,eval,record}
# Env:     H100 image, GPU=<n>
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-VJS triplet DB (100 prompt × 4 seed)}"; TODO_TITLE="OpenVid 물리 사건 prompt 100 × seed 4 생성 → 정확 VJS → (prompt, chosen = VJS 최고, rejected = 최저) DB + VideoPhy PC·SA·u_mag (검증용)"
TODO_CRITERION="구축 완료 = triplets.jsonl·db_summary.json. VJS chosen 의 PC 가 rejected 보다 높은 비율 (짝 100 중)·이항 p·prompt 안 순열 p 는 결과로 적음 (판정 아님)"
# --num_gpus N (또는 env NUM_GPUS; 2026-11-27 모든 실험 공통): GPU=<번호[,번호…]> 의 앞 N 장. N > 그 수 → exit 2
for ((_i = 1; _i <= $#; _i++)); do _a="${!_i}"; if [[ "${_a}" == --num_gpus ]]; then _j=$((_i + 1)); (( _j <= $# )) || { echo "--num_gpus 뒤에 값이 없음" >&2; exit 2; }; NUM_GPUS="${!_j}"; elif [[ "${_a}" == --num_gpus=* ]]; then NUM_GPUS="${_a#--num_gpus=}"; [[ -n "${NUM_GPUS}" ]] || { echo "--num_gpus= 값이 비었음" >&2; exit 2; }; fi; done
export NUM_GPUS="${NUM_GPUS:-1}"; [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "[vjs_triplet_db_agrees_pc] --num_gpus 는 1 이상 정수: ${NUM_GPUS}" >&2; exit 2; }
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[vjs_triplet_db_agrees_pc] GPU=<번호[,번호…]> 를 주세요 (예 GPU=3, GPU=0,1,2,3)" >&2; exit 2; }
IFS=, read -r -a _gl <<< "${GPU}"; (( NUM_GPUS <= ${#_gl[@]} )) || { echo "[vjs_triplet_db_agrees_pc] --num_gpus ${NUM_GPUS} > 보이는 GPU ${#_gl[@]} 장 (GPU=${GPU})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${NUM_GPUS}}")"; unset _i _j _a _gl   # 앞 N 장만
[[ "$(tr , '\n' <<< "${GPU}" | sort -u | wc -l)" == "${NUM_GPUS}" ]] || { echo "GPU=${GPU}: 같은 GPU 번호가 두 번 (lock 이 걸림)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" TP_GPU="${GPU}" GPU_WAIT=0 YIELD_GPU=0
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh" || exit 2
export GPU_LOCK="${GPU_LOCK-}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
export TP_DB_ONLY=1
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_triplet_pref_body.sh)" || exit 2
