#!/bin/bash
# all_methods_wan22
# run_all
# =====================================================================================================
# Exp: main_results / physical_aware — Wan2.2-TI2V-5B 의 모든 method (offline, H100 80 GB × 4)
# 학습 규모 (자동): 이 서버의 OpenVid clip 을 세어 최대 64,000 개, 1 epoch, batch 4 (shells/others/physical_aware/_train_scale.sh). latent 는 필요할 때 읽음.
# 순서: 학습 목록 → 학습 latent (GPU 나눠서) → 학습 clip VJS 측정 (GPU 나눠서) → method 하나당 GPU 한 장으로 학습·벤치마크별 평가 → 표
# Run:     bash shells/offline/exp_main/_all/all_methods_wan22.sh     (끊기면 같은 명령)     GPU 고르기: GPUS="0 1"     일부만: ONLY="base"     Dry-run: DRY_RUN=1 …
# 값:      MAX_CLIPS (기본 64000) TRAIN_BATCH (기본 4) OPENVID_ROOT OPENVID_META, 작은 고정 설정: TRAIN_SCALE=fixed
# log:     workdir/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/pool/<method>.log
# =====================================================================================================
set -o pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${D}/../../../others/_paths.sh"; source "$(wd_shell common/physical_aware/_gpu_pool.sh)"; source "$(wd_shell common/physical_aware/_train_scale.sh)"
pool_job() {   # method 학습·VideoPhy → 자기 prompt 로 VideoPhy-2 · PhyGenBench
  local g=ours; case "$1" in baseline|physvid|base|videorepa|videorepa_released|pgml|pgml_trans|wmreward) g=baselines;; esac
  local -a e=(); [[ "${TRAIN_SCALE:-auto}" == fixed ]] || case "$1" in vjs_infonce*) e=(env STEPS="$(infonce_steps)");; esac
  "${e[@]}" bash "${D}/../_rows/${g}/$1_wan22.sh" && ONLY="$1" bash "${D}/extra_benches_wan22.sh"
}
sel() { local m; for m in "$@"; do [[ -z "${ONLY:-}" || " ${ONLY} " == *" ${m} "* ]] && printf '%s ' "${m}"; done; }
sel_extra() { local m; for m in "$@"; do [[ -n "${ONLY:-}" && " ${ONLY} " == *" ${m} "* ]] && printf '%s ' "${m}"; done; }   # 기본 목록 밖 행: ONLY 로 이름을 줄 때만 (spectral·vjs 의 vs_* 가 씀, 2026-11-20)
METHODS="$(sel baseline base videorepa pgml pgml_trans aprx_vjs vjs_rw vjs_rw_temporal lpmc_trans vjs_infonce vjs_infonce_temporal)$(sel_extra vjs_draft)"
LATE="$(sel_extra wmreward)"   # baseline 생성이 끝난 뒤에만 (WMReward BoN 은 baseline 영상을 씀; pool 밖에서 차례로)
needs_train && { train_scale Wan2.2-TI2V-5B-Diffusers 121 || exit 1; }
pool_init Wan2.2-TI2V-5B-Diffusers
if needs_train; then
scale_prepare wan Wan2.2-TI2V-5B-Diffusers 704 1280 121 || exit 1
fi
if rw_needed ${METHODS}; then   # rw 캐시를 읽는 method 보다 먼저, GPU 를 나눠 측정 (실패하면 pool 을 시작하지 않음)
export B9_RW_SHARDS="${POOL_GPUS[*]}"
echo "===== 학습 clip VJS 측정"; B9_RW_ONLY=1 bash "${D}/../_rows/ours/vjs_rw_temporal_wan22.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; echo "[all] VJS 측정 실패" >&2; exit 1; }
unset B9_RW_SHARDS; export B9_RW_READY=1
fi
pool_phase ${METHODS}
pool_finish; rc=$?
for m in ${LATE}; do echo "===== ${m} (baseline 뒤)"; pool_job "${m}" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }; done
[[ "${ALL_SKIP_TABLE:-0}" == 1 ]] || bash "${D}/make_full_table_wan22.sh" || rc=1
(( rc == 0 )) && echo "[Done] run_all_wan (offline)"; exit "${rc}"
