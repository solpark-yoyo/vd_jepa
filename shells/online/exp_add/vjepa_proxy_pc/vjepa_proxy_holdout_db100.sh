#!/bin/bash
# V-JEPA proxy 보류 영상 DB (생성형 seed 1000 × prompt 100 · OpenVid 100 새 표본) — vjepa_proxy_beats_wmreward 에서 고른 proxy 를 처음 보는 영상에서 다시 재기 위한 DB, A6000
# =====================================================================================================
# 실험 목표: dev DB (topk_vjs_and_wmreward_track_pc_db100) 에서 여러 proxy 를 시도해 고른 결과는 과대평가될 수 있음 (Codex vjepa_proxy r1·r2·v2) →
#            같은 절차로 만든 새 영상 200 개에서 PC·Full VJS·WMReward 를 재 두고, 고정한 proxy 를 그 위에서 한 번만 잰다.
# Datasets:  생성형 = main table 후보 1 (VideoPhy 앞 100 prompt × seed 1000, Wan2.2-TI2V-5B 480×832×97 NFE 50; dev 는 후보 0 = seed 0) 읽기만
#            OpenVid = jepa_sample 길이 ≥ 4 s 중 dev 100 개를 뺀 나머지에서 seed 1 무작위 100. IntPhys 2 는 쓰지 않음 (사용자 2026-11-29).
# 방법:      db100 과 같은 몸통 (proxy_pc_spearman_body.sh): 목록 → full VJS (T16 fps4 center) → 그 구간 clip → VideoPhy PC → WMReward → 표
#            그 뒤 dev 에서 미리 고정한 proxy 만 (research_log/physical_aware/vjepa_proxy_prereg_261129.md) 보류 영상에서 한 번 잼:
#            GPU=2,3 VP_NUM_GPUS=2 VP_PROXIES=surp_s4_24,ens_vjs_s4,voe_surprise VP_PREREG=surp_s4_24,ens_vjs_s4,voe_surprise VP_DB100=<이 실험 폴더> VP_EXP=…/vjepa_proxy_beats_wmreward/holdout_n100 bash …/vjepa_proxy_beats_wmreward.sh
# 결과:      workdir/_analysis/physical_aware/vjepa_proxy_holdout_db100/{results,eval,record}
# Run:       GPU=2,3 PS_NUM_GPUS=2 bash shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh    Detach: DETACH=1 …   (끊기면 같은 명령)
# Env:       A6000 48 GB, conda env vd. 추정 (실측 아님): full VJS 200 × 236 s ≈ 13 GPU-h (2 장 ≈ 6.5 h) + VideoPhy·WMReward ≈ 1 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-V-JEPA proxy 보류 영상 DB (생성형 seed 1000 · OpenVid seed 1)}"; TODO_TITLE="dev 와 겹치지 않는 영상 200 개의 PC·Full VJS·WMReward (proxy 확정용)"
TODO_CRITERION="구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 표가 만들어짐"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호 또는 쉼표 목록> 필수. GPU_LOCK 은 GPU 마다 따로, 기본 GPU_WAIT=0 YIELD_GPU=0.
# 여러 GPU (사용자 규칙 2026-11-27): PS_NUM_GPUS=N (기본 1) 이면 GPU 목록의 앞 N 개에 영상을 i % N 으로 나눔 (batch 는 GPU 하나당, 결과는 N 과 무관).
#   예 GPU=2,3 PS_NUM_GPUS=2 …   N 이 보이는 GPU 수보다 크면 exit 2. 다른 N 으로 이어 돌려도 끝난 영상은 건너뜀.
unset SHARD_ID NUM_SHARDS   # 바깥 env 의 shard 값을 물려받으면 N=1 단계가 일부 영상만 돎 (Codex mgpu r1); shard 는 이 shell 이 정함
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[holdout] GPU=<번호 또는 쉼표 목록> 을 주세요 (예 GPU=2 · GPU=2,3)" >&2; exit 2; }
PS_NUM_GPUS="${PS_NUM_GPUS:-${NUM_GPUS:-1}}"; unset NUM_GPUS   # 자식 (measure·videophy_eval) 이 자기 다중 GPU 를 또 켜지 않게 (Codex mgpu r2)
[[ "${PS_NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "[holdout] PS_NUM_GPUS 는 양의 정수" >&2; exit 2; }
IFS=',' read -r -a _gl <<< "${GPU}"
(( PS_NUM_GPUS <= ${#_gl[@]} )) || { echo "[holdout] PS_NUM_GPUS=${PS_NUM_GPUS} > 보이는 GPU ${#_gl[@]} 개 (GPU=${GPU})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${PS_NUM_GPUS}}")"; GPU0="${_gl[0]}"; unset _gl   # 앞 N 개만 씀
export GPU GPU0 PS_NUM_GPUS CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
# 임시·cache 는 공통 초기화 (_common.sh → _runtime_env.sh) 전에 workdir 안으로 (Codex mgpu r2)
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)" || exit 2
export TMPDIR="${PS_TMPDIR:-${_root}/workdir/online/_tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-${_root}/workdir/online/_cache}"
for _p in "${TMPDIR}" "${XDG_CACHE_HOME}"; do   # 실제 경로 (.. · symlink 풀어서) 가 workdir/ 안이어야 함 (Codex vpb1 r1)
  case "$(realpath -m "${_p}")" in "${_root}/workdir/"*) ;; *) echo "[holdout] 임시·cache 경로는 workdir/ 안이어야 함: ${_p}" >&2; exit 2;; esac
done; unset _p
TMPDIR="$(realpath -m "${TMPDIR}")"; XDG_CACHE_HOME="$(realpath -m "${XDG_CACHE_HOME}")"; export TMPDIR XDG_CACHE_HOME   # 검사한 절대 경로를 넘김 (Codex vpb1 r2)
[[ "${DRY_RUN:-0}" == 1 ]] || { mkdir -p "${TMPDIR}" && [[ -w "${TMPDIR}" ]]; } || { echo "[holdout] TMPDIR (${TMPDIR}) 에 쓸 수 없음" >&2; exit 2; }
unset _root
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
_fmt="${ROOT}/workdir/online/_locks/a6000_gpu{gpu}.lock"; export GPU_LOCK_FMT="${GPU_LOCK_FMT:-${_fmt}}"; unset _fmt   # GPU 마다 lock (여러 GPU 단계는 shard 마다 자기 GPU lock)
export GPU_LOCK="${GPU_LOCK-${GPU_LOCK_FMT//\{gpu\}/${GPU0}}}"
for _p in "${GPU_LOCK}" "${GPU_LOCK_FMT}"; do [[ -z "${_p}" ]] && continue   # lock 도 workdir/ 안에만 (Codex vpb1 r1)
  case "$(realpath -m "${_p}")" in "${ROOT}/workdir/"*) ;; *) echo "[holdout] GPU lock 경로는 workdir/ 안이어야 함: ${_p}" >&2; exit 2;; esac
done; unset _p
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export PS_DBS="${PS_DBS:-openvid gen}" PS_N="${PS_N:-100}" PS_GEN_SEED="${PS_GEN_SEED:-1000}" PS_T="${PS_T:-16}" PS_FPS="${PS_FPS:-4}" PS_BATCH="${PS_BATCH:-2}"
# VideoPhy batch 기본 1 (2026-11-27 GPU 시험: 같은 영상의 PC 가 batch 구성에 따라 최대 0.031 달라짐 (bf16) → N·batch 와 무관한 값을 위해 영상 하나씩)
export PS_VP_BATCH="${PS_VP_BATCH:-1}" PS_VP_CHUNK="${PS_VP_CHUNK:-25}" PS_WM_BATCH="${PS_WM_BATCH:-4}" PS_KS="${PS_KS:-1,2,4,8,16}" PS_ALPHA="${PS_ALPHA:-0.05}" PS_MAX_HOURS="${PS_MAX_HOURS:-8}"
export PS_LS_SHELL="${PS_LS_SHELL:-${ROOT}/shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh}"
export PS_GEN_DIR="${PS_GEN_DIR:-${ROOT}/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/bon_cands/vpfirst100_seed0_480x832x97_ncand4_stride1000/cand/c1}"
# OpenVid 보류 표본: dev 목록을 빼고 seed 1 (몸통 pick_openvid 가 씀; leading sgv 와의 대조·VJS 복사는 하지 않음)
export PS_OV_SEED="${PS_OV_SEED:-1}" PS_OV_EXCLUDE="${PS_OV_EXCLUDE:-${ROOT}/workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/record/openvid/list.csv}"
PS_OV_EXCLUDE="$(realpath "${PS_OV_EXCLUDE}")" || { echo "[holdout] dev OpenVid 목록 없음" >&2; exit 2; }; export PS_OV_EXCLUDE
[[ -f "${PS_OV_EXCLUDE}" ]] || { echo "[holdout] dev OpenVid 목록 없음: ${PS_OV_EXCLUDE}" >&2; exit 2; }
export PS_REQ_DBS="gen openvid"   # 완료 판정에 IntPhys 2 를 요구하지 않음
for _db in ${PS_DBS}; do [[ "${_db}" == openvid || "${_db}" == gen ]] || { echo "[holdout] PS_DBS 는 openvid·gen (IntPhys 2 안 씀): ${_db}" >&2; exit 2; }; done
source "$(wd_shell common/physical_aware/proxy_pc_spearman_body.sh)" || exit 2
