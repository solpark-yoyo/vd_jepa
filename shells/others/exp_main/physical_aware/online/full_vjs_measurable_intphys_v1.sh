#!/bin/bash
# =====================================================================================================
# Exp: B1 (online, RTX 4090 24 GB 공용) `실험 구축` 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline
# 목적: JEPA Score 와 physical plausibility 를 비교할 data 와 측정 도구를 마련하고자 한다 (offline full_vjs_measurable_intphys_v1.sh 와 같은 code, 기본값만 4090 용).
# 판정 기준: 두 집합 모두 video 별 score 가 나옴
# 선행: 없음
# Run:     bash shells/others/exp_main/physical_aware/online/full_vjs_measurable_intphys_v1.sh          (ROOT 에서; 끊기면 같은 명령으로 이어서)
#          SPLIT=Debug LIMIT_SCENES=2 bash …/online/run_B1.sh             (시험: 8 clip, clip 당 초·peak VRAM)
#          N_SCENES=<n> SCENE_SEED=0 bash …/online/run_B1.sh              (condition 층화 scene 부분 표본)
#          N_VIDEOS=10 SCENE_SEED=0 bash …/online/run_B1.sh  (보기용: 5 scene × 같은 pair 의 타당·위반 한 쌍)
# Detach:  DETACH=1 bash …/online/run_B1.sh   → tmux session jepa_B1_online (로그 workdir/exp_main/physical_aware/online/B1/log/B1.log)
# Dry-run: DRY_RUN=1 bash …/online/run_B1.sh
# Env:     T=8 FPS=4 BATCH=1 (T=16 은 15.4 GB·clip 당 약 3 분이라 변수로만), B1_MAX_HOURS=6 (누적 GPU 시간 상한),
#          NO_WAIT=1 이면 GPU 빈 것 기다리지 않음 (기본: shells/others/check/gpu_wait.sh, 30 분 연속 idle), CUDA_VISIBLE_DEVICES=0, conda env vd
# 결과:    workdir/exp_main/physical_aware/online/B1/ (offline 결과와 따로), 요약 research_log/physical_aware/LOOP_RESULTS.md
# =====================================================================================================
# 1. [Parser]  — online 기본값만 정하고 offline full_vjs_measurable_intphys_v1.sh (같은 _todo.sh·_cfg.sh·python) 를 부름
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
export RES_ROOT_REL="${RES_ROOT_REL:-workdir/exp_main/physical_aware/online}"
export T="${T:-8}" FPS="${FPS:-4}" BATCH="${BATCH:-1}" B1_MAX_HOURS="${B1_MAX_HOURS:-6}" CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export B_PYTHON="${B_PYTHON:-$(conda info --base 2>/dev/null || echo "${HOME}/anaconda3")/envs/${CONDA_ENV:-vd}/bin/python}"
export PYTHONNOUSERSITE=1
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then
    S="${TMUX_SESSION:-jepa_B1_online}"
    tmux has-session -t "${S}" 2>/dev/null && { echo "tmux session ${S} 가 이미 있음 (tmux attach -t ${S})" >&2; exit 4; }
    vars=""; for v in SPLIT LIMIT_SCENES N_SCENES N_VIDEOS SCENE_SEED T FPS BATCH B1_MAX_HOURS NO_WAIT CUDA_VISIBLE_DEVICES B_PYTHON RES_ROOT_REL MODEL_KEY PS_DATA_ROOT IP2_ROOT FORCE IDLE_CHECKS IDLE_INTERVAL; do
        [[ -n "${!v+set}" ]] && vars+="${v}=$(printf '%q' "${!v}") "; done
    tmux new-session -d -s "${S}" "cd $(printf '%q' "$(pwd)") && env ${vars} DETACH=0 bash $(printf '%q' "${HERE}/full_vjs_measurable_intphys_v1.sh"); echo \"[run_B1 online] exit \$?\"; sleep 5"
    echo "[run_B1 online] tmux session ${S} 에서 시작 (tmux attach -t ${S})"; exit 0
fi
# 2. [Run]
if [[ "${NO_WAIT:-0}" != 1 && "${DRY_RUN:-0}" != 1 ]]; then
    bash "${HERE}/../../../check/gpu_wait.sh" || { echo "[run_B1 online] GPU 가 비지 않음 (gpu_wait)" >&2; exit 75; }
fi
nice -n "${NICE:-10}" bash "${HERE}/../full_vjs_measurable_intphys_v1.sh" "$@"; rc=$?
# [Done]
echo "[run_B1 online] exit ${rc} → ${RES_ROOT_REL}/B1/ (B1.json, B1_scores/${SPLIT:-Main}_T=${T}_fps=${FPS}/timing.csv)"; exit ${rc}
