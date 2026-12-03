#!/bin/bash
# all_methods_cogvideox
# run_all
# =====================================================================================================
# Exp: main_results / physical_aware — CogVideoX-5B 의 모든 method (offline, H100 80 GB × 4)
# 학습 규모 (자동): 이 서버의 OpenVid clip 을 세어 최대 64,000 개, 1 epoch, batch 4 (shells/others/physical_aware/_train_scale.sh). latent 는 필요할 때 읽음.
# 순서: 학습 목록 → 학습 latent (GPU 나눠서) → 학습 clip VJS 측정 (GPU 나눠서) → method 하나당 GPU 한 장으로 학습·벤치마크별 평가 → 표
# Run:     bash shells/offline/exp_main/_all/all_methods_cogvideox.sh     (끊기면 같은 명령)     GPU 고르기: GPUS="0 1"     일부만: ONLY="base"     Dry-run: DRY_RUN=1 …
# 값:      MAX_CLIPS (기본 64000) TRAIN_BATCH (기본 4) OPENVID_ROOT OPENVID_META, 작은 고정 설정: TRAIN_SCALE=fixed
# log:     workdir/CogVideoX-5b/_runs/physical_aware/pool/<method>.log
# =====================================================================================================
set -o pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${D}/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/_gpu_pool.sh)"; source "$(wd_shell common/physical_aware/_train_scale.sh)"
pool_job() {   # method 학습·VideoPhy → 자기 prompt 로 VideoPhy-2 · PhyGenBench
  local g=ours; case "$1" in baseline|physvid|base|videorepa|videorepa_released|pgml|pgml_trans) g=baselines;; esac
  local -a e=(); case "$1" in baseline|videorepa_released) e=(env -u CLIPS -u STEPS -u BATCH);; esac     # 학습 없는 method 는 학습 값을 받지 않음
  [[ "${TRAIN_SCALE:-auto}" == fixed ]] || case "$1" in vjs_infonce*) e=(env STEPS="$(infonce_steps)");; esac
  "${e[@]}" bash "${D}/../_rows/${g}/$1_cogvideox.sh" && ONLY="$1" bash "${D}/extra_benches_cogvideox.sh"
}
sel() { local m; for m in "$@"; do [[ -z "${ONLY:-}" || " ${ONLY} " == *" ${m} "* ]] && printf '%s ' "${m}"; done; }
METHODS="$(sel baseline videorepa_released base videorepa pgml pgml_trans aprx_vjs vjs_rw vjs_rw_temporal lpmc_trans vjs_infonce vjs_infonce_temporal)"
needs_train && { train_scale CogVideoX-5b 49 || exit 1; }
pool_init CogVideoX-5b
if needs_train; then
scale_prepare cogvideox CogVideoX-5b 480 720 49 || exit 1
fi
if rw_needed ${METHODS}; then   # rw 캐시를 읽는 method 보다 먼저, GPU 를 나눠 측정 (실패하면 pool 을 시작하지 않음)
echo "===== 학습 clip VJS 측정"; COG_RW_SHARDS="${POOL_GPUS[*]}" COG_RW_ONLY=1 bash "${D}/../_rows/ours/vjs_rw_temporal_cogvideox.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; echo "[all] VJS 측정 실패" >&2; exit 1; }
export COG_RW_READY=1
fi
pool_phase ${METHODS}
pool_finish; rc=$?
[[ "${ALL_SKIP_TABLE:-0}" == 1 ]] || bash "${D}/make_full_table_cogvideox.sh" || rc=1
(( rc == 0 )) && echo "[Done] run_all_cogvideox (offline)"; exit "${rc}"
