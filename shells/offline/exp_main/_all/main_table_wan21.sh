#!/bin/bash
# main_table_wan21
# run_main
# =====================================================================================================
# Exp: main_results / physical_aware — 논문 본 표 (Wan2.1-T2V-1.3B): baseline = 원본 · PhysVid, ours = base · aprx_vjs · vjs_rw_temporal · vjs_infonce · vjs_infonce_temporal (offline, H100 80 GB × 4)
# 학습 규모 (자동): 이 서버의 OpenVid clip 을 세어 최대 64,000 개, 1 epoch, batch 4 (shells/others/physical_aware/_train_scale.sh). latent 는 필요할 때 읽음.
# 순서: 학습 목록 → 학습 latent (GPU 나눠서) → 학습 clip VJS 측정 (GPU 나눠서) → method 하나당 GPU 한 장으로 학습·벤치마크별 평가 → 표
# Run:     bash shells/offline/exp_main/_all/main_table_wan21.sh     (끊기면 같은 명령)     GPU 고르기: GPUS="0 1"     일부만: ONLY="base"     Dry-run: DRY_RUN=1 …
# 값:      MAX_CLIPS (기본 64000) TRAIN_BATCH (기본 4) OPENVID_ROOT OPENVID_META, 작은 고정 설정: TRAIN_SCALE=fixed
# log:     workdir/Wan2.1-T2V-1.3B-Diffusers/_runs/physical_aware/pool/<method>.log
# =====================================================================================================
set -o pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${D}/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/_gpu_pool.sh)"; source "$(wd_shell common/physical_aware/_train_scale.sh)"
pool_job() {   # method 학습·VideoPhy → 자기 prompt 로 VideoPhy-2 · PhyGenBench
  local g=ours; case "$1" in baseline|physvid|base|videorepa|videorepa_released|pgml|pgml_trans) g=baselines;; esac
  local -a e=(); [[ "${TRAIN_SCALE:-auto}" == fixed ]] || case "$1" in vjs_infonce*) e=(env STEPS="$(infonce_steps)");; esac
  "${e[@]}" bash "${D}/../_rows/${g}/$1_wan21.sh" && ONLY="$1" bash "${D}/extra_benches_wan21.sh"
}
sel() { local m; for m in "$@"; do [[ -z "${ONLY:-}" || " ${ONLY} " == *" ${m} "* ]] && printf '%s ' "${m}"; done; }
METHODS="$(sel baseline physvid base aprx_vjs vjs_rw_temporal vjs_infonce vjs_infonce_temporal)"
needs_train && { train_scale Wan2.1-T2V-1.3B-Diffusers 81 || exit 1; }
pool_init Wan2.1-T2V-1.3B-Diffusers
if needs_train; then
scale_prepare wan21 Wan2.1-T2V-1.3B-Diffusers 480 832 81 || exit 1
fi
if rw_needed ${METHODS}; then   # rw 캐시를 읽는 method 보다 먼저, GPU 를 나눠 측정 (실패하면 pool 을 시작하지 않음)
export B9_RW_SHARDS="${POOL_GPUS[*]}"
echo "===== 학습 clip VJS 측정"; B9_RW_ONLY=1 bash "${D}/../_rows/ours/vjs_rw_temporal_wan21.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; echo "[main] VJS 측정 실패" >&2; exit 1; }
unset B9_RW_SHARDS; export B9_RW_READY=1
fi
pool_phase ${METHODS}
pool_finish; rc=$?
_rows="${METHODS% }"; ROWS="${_rows// /,}" bash "${D}/make_full_table_wan21.sh" || rc=1
(( rc == 0 )) && echo "[Done] run_main_wan21 (offline)"; exit "${rc}"
