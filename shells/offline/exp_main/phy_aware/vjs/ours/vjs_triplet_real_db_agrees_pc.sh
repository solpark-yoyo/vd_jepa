#!/bin/bash
# 실영상 VJS triplet DB (Something-Something v2, offline)
# =====================================================================================================
# Exp: `메인 실험` VJS triplet 선호 학습의 실영상 판 (2026-11-25 사용자 지시): SSv2 물리 행동 template (caption) 마다 실제 영상 K 개의 정확 VJS →
#      (caption, pos = VJS 최대, neg = 최소) + 메타 (두 VJS·u_mag·원본 id·label), VideoPhy SA·PC 는 검증용.
# 목적: 실영상에서도 VJS 가 같은 caption 안 물리 타당성 (VideoPhy PC) 순서를 따르는지 + 실영상 선호 data 를 만듦 (이걸로 DPO 를 할지는 결과 본 뒤 사용자 결정).
# 판정 기준 (미리 정함): 구축 완료 = triplets.jsonl·db_summary.json. VJS pos 의 PC 가 neg 보다 높은 비율 (짝 TR_N 중, 동점 포함 분모)·이항 p·caption 안 순열 p 는 결과로 적음.
# 선행: datasets/ssv2/raw (labels·train·validation json + tar 조각 TR_CHUNKS; datasets/ssv2/SOURCE.md)
# Run:     GPU=3 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_triplet_real_db_agrees_pc.sh   (multi-GPU: GPU=0,1,2,3 bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_triplet_real_db_agrees_pc.sh --num_gpus 4)   Detach: DETACH=1 …   Dry-run: DRY_RUN=1 …   (끊기면 같은 명령)
# 값:      TR_* (아래) · TP_* (shells/offline/physical_aware/_cfg.sh)   몸통: shells/others/physical_aware/vjs_triplet_real_body.sh
# 결과:    workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/vjs_triplets/ssv2<N>x<K>_jT<T>fps<fps>/{results,eval,record}
# Env:     H100 image. 추정: 정확 VJS T16 ≈ 235 s/영상 → 400 영상 ≈ 26 h
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; TODO_NAME="${TODO_NAME:-실영상 VJS triplet DB (SSv2)}"
TODO_TITLE="SSv2 물리 행동 caption 마다 실영상 K 개의 정확 VJS 최대·최소 짝 + VideoPhy PC 일치율"
TODO_CRITERION="구축 완료 = triplets.jsonl·db_summary.json; PC 일치율·이항 p·순열 p 는 결과 (판정 아님)"
# --num_gpus N (또는 env NUM_GPUS; 2026-11-27 모든 실험 공통): GPU=<번호[,번호…]> 의 앞 N 장. N > 그 수 → exit 2
for ((_i = 1; _i <= $#; _i++)); do _a="${!_i}"; if [[ "${_a}" == --num_gpus ]]; then _j=$((_i + 1)); (( _j <= $# )) || { echo "--num_gpus 뒤에 값이 없음" >&2; exit 2; }; NUM_GPUS="${!_j}"; elif [[ "${_a}" == --num_gpus=* ]]; then NUM_GPUS="${_a#--num_gpus=}"; [[ -n "${NUM_GPUS}" ]] || { echo "--num_gpus= 값이 비었음" >&2; exit 2; }; fi; done
export NUM_GPUS="${NUM_GPUS:-1}"; [[ "${NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "[vjs_triplet_real_db_agrees_pc] --num_gpus 는 1 이상 정수: ${NUM_GPUS}" >&2; exit 2; }
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[vjs_triplet_real_db_agrees_pc] GPU=<번호[,번호…]> 를 주세요 (예 GPU=3, GPU=0,1,2,3)" >&2; exit 2; }
IFS=, read -r -a _gl <<< "${GPU}"; (( NUM_GPUS <= ${#_gl[@]} )) || { echo "[vjs_triplet_real_db_agrees_pc] --num_gpus ${NUM_GPUS} > 보이는 GPU ${#_gl[@]} 장 (GPU=${GPU})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${NUM_GPUS}}")"; unset _i _j _a _gl   # 앞 N 장만
[[ "$(tr , '\n' <<< "${GPU}" | sort -u | wc -l)" == "${NUM_GPUS}" ]] || { echo "GPU=${GPU}: 같은 GPU 번호가 두 번 (lock 이 걸림)" >&2; exit 2; }
export CUDA_VISIBLE_DEVICES="${GPU}" TP_GPU="${GPU}" GPU_WAIT=0 YIELD_GPU=0
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh" || exit 2
export GPU_LOCK="${GPU_LOCK-}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/vjs_triplet_real_body.sh)" || exit 2
