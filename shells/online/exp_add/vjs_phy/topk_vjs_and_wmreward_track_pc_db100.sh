#!/bin/bash
# Full VJS · Top-k VJS · WMReward 가 물리 타당성 (VideoPhy PC) 을 따라가는가 — DB 3 개 × 100 영상 Spearman 표, A6000 (GT [보조 실험] [vd_jepa: aux] Full VJS vs PC correlation, 노션 261201)
# =====================================================================================================
# 실험 목표: diversity 를 높인 DB (prompt 100 × seed 1 생성형 video, 공개 OpenVid·IntPhys 2 각 100) 에서 어느 proxy 가 PC 순서를 따라가는지 안다.
# 후보:      Full VJS, Top-1·2·4·8·16 (근사 top-k VJS = 앞 k 개 singular value), WMReward (reward = −surprise; scorer ViT-L (논문 ViT-g))
# Datasets:  생성형 = VideoPhy 앞 100 prompt × seed 0 (Wan2.2-TI2V-5B 480×832×97 NFE 50; main table 의 후보 0 영상을 읽기만, 다시 생성 안 함)
#            OpenVid (jepa_sample 길이 ≥ 4 s 중 seed 0 무작위 100; leading sgv n100 과 같은 표본, 그 run 이 잰 VJS 는 복사해 이어 잼)
#            IntPhys 2 는 이 run 에서 뺌 (2026-11-27 사용자): GPU3 leading_sgv_intphys2_pairs (장면 100 × 짝) 결과로 표를 따로 채움
# 방법:      영상마다 full VJS (T16 fps 4 center) · singular value 전부 · VideoPhy PC (VJS 구간) · WMReward (VJS 구간) —> DB 마다 proxy 대 PC Spearman ρ, 양쪽 p
# 결과 표:   행 Full VJS · Top-1·2·4·8·16 · WMReward, 열 Generated · OpenVid · IntPhys 2 ρ, 양쪽 순열 p < PS_ALPHA (기본 0.05) 이고 n ≥ 20 인 칸은 굵게·* (판정은 표를 보고 사용자가)
#            workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/{results/proxy_pc_spearman_table.{md,csv}, eval/<db>/proxy_pc_spearman.*, record/<db>/}
# Run:       GPU=2 bash shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 …   (끊기면 같은 명령)
#            한 실행을 여러 GPU 에: GPU=2,3 PS_NUM_GPUS=2 …  (VJS·VideoPhy·WMReward 를 영상 i % N 으로 나눠 돌리고 merge; 값은 N=1 과 같음)
#            DB 를 GPU 마다 따로: GPU=2 PS_DBS=openvid … · GPU=3 PS_DBS=gen …  (lock 은 DB 마다; 나중에 끝난 쪽의 합친 표에 세 DB 가 다 들어감)
# Env:       A6000 48 GB, conda env vd. 추정 (실측 아님): gen full VJS T16 100 × 236 s ≈ 6.6 h + VideoPhy ≈ 0.3 h + WMReward 100 ≈ 0.5 h;
#            OpenVid 남은 VJS (100 − 복사분) × 240 s + VideoPhy·WMReward ≈ 1 h. 2026-11-27 기준 OpenVid 68 개 복사 → 둘 다 한 GPU 면 ≈ 10 h.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100)}"; TODO_TITLE="생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시)"
TODO_CRITERION="구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)"
# A6000 (8 GPU 공용 서버, 사용자가 GPU 2,3 을 배정 2026-11-23): GPU=<번호 또는 쉼표 목록> 필수. GPU_LOCK 은 GPU 마다 따로, 기본 GPU_WAIT=0 YIELD_GPU=0.
# 여러 GPU (사용자 규칙 2026-11-27): PS_NUM_GPUS=N (기본 1) 이면 GPU 목록의 앞 N 개에 영상을 i % N 으로 나눔 (batch 는 GPU 하나당, 결과는 N 과 무관).
#   예 GPU=2,3 PS_NUM_GPUS=2 …   N 이 보이는 GPU 수보다 크면 exit 2. 다른 N 으로 이어 돌려도 끝난 영상은 건너뜀.
unset SHARD_ID NUM_SHARDS   # 바깥 env 의 shard 값을 물려받으면 N=1 단계가 일부 영상만 돎 (Codex mgpu r1); shard 는 이 shell 이 정함
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[db100] GPU=<번호 또는 쉼표 목록> 을 주세요 (예 GPU=2 · GPU=2,3)" >&2; exit 2; }
PS_NUM_GPUS="${PS_NUM_GPUS:-${NUM_GPUS:-1}}"; unset NUM_GPUS   # 자식 (measure·videophy_eval) 이 자기 다중 GPU 를 또 켜지 않게 (Codex mgpu r2)
[[ "${PS_NUM_GPUS}" =~ ^[1-9][0-9]*$ ]] || { echo "[db100] PS_NUM_GPUS 는 양의 정수" >&2; exit 2; }
IFS=',' read -r -a _gl <<< "${GPU}"
(( PS_NUM_GPUS <= ${#_gl[@]} )) || { echo "[db100] PS_NUM_GPUS=${PS_NUM_GPUS} > 보이는 GPU ${#_gl[@]} 개 (GPU=${GPU})" >&2; exit 2; }
GPU="$(IFS=,; echo "${_gl[*]:0:${PS_NUM_GPUS}}")"; GPU0="${_gl[0]}"; unset _gl   # 앞 N 개만 씀
export GPU GPU0 PS_NUM_GPUS CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
# 임시·cache 는 공통 초기화 (_common.sh → _runtime_env.sh) 전에 workdir 안으로 (Codex mgpu r2)
_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../.." && pwd -P)" || exit 2
export TMPDIR="${PS_TMPDIR:-${_root}/workdir/online/_tmp}" XDG_CACHE_HOME="${XDG_CACHE_HOME:-${_root}/workdir/online/_cache}"
for _p in "${TMPDIR}" "${XDG_CACHE_HOME}"; do   # 실제 경로 (.. · symlink 풀어서) 가 workdir/ 안이어야 함 (Codex vpb1 r1)
  case "$(realpath -m "${_p}")" in "${_root}/workdir/"*) ;; *) echo "[db100] 임시·cache 경로는 workdir/ 안이어야 함: ${_p}" >&2; exit 2;; esac
done; unset _p
TMPDIR="$(realpath -m "${TMPDIR}")"; XDG_CACHE_HOME="$(realpath -m "${XDG_CACHE_HOME}")"; export TMPDIR XDG_CACHE_HOME   # 검사한 절대 경로를 넘김 (Codex vpb1 r2)
[[ "${DRY_RUN:-0}" == 1 ]] || { mkdir -p "${TMPDIR}" && [[ -w "${TMPDIR}" ]]; } || { echo "[db100] TMPDIR (${TMPDIR}) 에 쓸 수 없음" >&2; exit 2; }
unset _root
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2   # ROOT (lock 자리)
_fmt="${ROOT}/workdir/online/_locks/a6000_gpu{gpu}.lock"; export GPU_LOCK_FMT="${GPU_LOCK_FMT:-${_fmt}}"; unset _fmt   # GPU 마다 lock (여러 GPU 단계는 shard 마다 자기 GPU lock)
export GPU_LOCK="${GPU_LOCK-${GPU_LOCK_FMT//\{gpu\}/${GPU0}}}"
for _p in "${GPU_LOCK}" "${GPU_LOCK_FMT}"; do [[ -z "${_p}" ]] && continue   # lock 도 workdir/ 안에만 (Codex vpb1 r1)
  case "$(realpath -m "${_p}")" in "${ROOT}/workdir/"*) ;; *) echo "[db100] GPU lock 경로는 workdir/ 안이어야 함: ${_p}" >&2; exit 2;; esac
done; unset _p
[[ "${DRY_RUN:-0}" == 1 || -z "${GPU_LOCK}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export PS_DBS="${PS_DBS:-openvid gen}" PS_N="${PS_N:-100}" PS_GEN_SEED="${PS_GEN_SEED:-0}" PS_T="${PS_T:-16}" PS_FPS="${PS_FPS:-4}" PS_BATCH="${PS_BATCH:-2}"
# VideoPhy batch 기본 1 (2026-11-27 GPU 시험: 같은 영상의 PC 가 batch 구성에 따라 최대 0.031 달라짐 (bf16) → N·batch 와 무관한 값을 위해 영상 하나씩)
export PS_VP_BATCH="${PS_VP_BATCH:-1}" PS_VP_CHUNK="${PS_VP_CHUNK:-25}" PS_WM_BATCH="${PS_WM_BATCH:-4}" PS_KS="${PS_KS:-1,2,4,8,16}" PS_ALPHA="${PS_ALPHA:-0.05}" PS_MAX_HOURS="${PS_MAX_HOURS:-8}"
export PS_LS_SHELL="${PS_LS_SHELL:-${ROOT}/shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh}"
export PS_GEN_DIR="${PS_GEN_DIR:-${ROOT}/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/bon_cands/vpfirst100_seed0_480x832x97_ncand4_stride1000/cand/c0}"
source "$(wd_shell common/physical_aware/proxy_pc_spearman_body.sh)" || exit 2
