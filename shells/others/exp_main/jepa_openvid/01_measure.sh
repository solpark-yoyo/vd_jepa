#!/bin/bash
# JEPA-SCORE 측정 → ${out_dir}/scores.jsonl + timing.csv (video 마다 걸린 시간·peak VRAM). 끊기면 같은 명령으로 이어서.
# online: GPU 가 비기를 기다렸다가 시작하고, 도중에 다른 사용자 작업이 보이면 멈췄다가 (exit 75) 다시 기다려 이어서 잰다.
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
set_log "${out_dir}/log"
PAUSE_SLEEP="${PAUSE_SLEEP:-60}"
quick="${IDLE_QUICK}"                                   # 멈췄다 (exit 75) 다시 할 때는 0 = IDLE_CHECKS 전부 기다림
while :; do
    if [[ "${WAIT_IDLE}" == 1 && "${DEVICE}" == cuda* ]]; then
        run -m utils_local.check.gpu_guard --checks "${IDLE_CHECKS}" --interval "${IDLE_INTERVAL}" \
            --max_used_mib "${IDLE_MAX_MIB}" --timeout_min "${IDLE_TIMEOUT_MIN}" --quick "${quick}" || die "GPU 가 비지 않음 (gpu_guard)"
    fi
    run -m utils_local.jepa_score.measure \
        --data_root "${data_root}" --model_key "${model_key}" --out "${out_dir}" --device "${DEVICE}" \
        --T "${T}" --fps "${FPS}" --stride "${STRIDE}" --window "${WINDOW}" --transform "${TRANSFORM}" --transform_seed "${TRANSFORM_SEED}" \
        --batch_size "${BATCH}" --jac_chunk "${JAC_CHUNK}" \
        --svd "${SVD}" --eps "${EPS}" --limit "${LIMIT}" --shard_id "${SHARD_ID}" --num_shards "${NUM_SHARDS}" \
        --yield_gpu "${YIELD_GPU}" --min_free_ram_gib "${MIN_FREE_RAM_GIB}" ${LIST:+--list "${LIST}"}
    rc=$?
    [[ "${DRY_RUN}" == 1 || ${rc} -ne 75 ]] && break
    echo "[01_measure] 멈춤 (exit 75: GPU 를 다른 작업이 쓰거나 RAM 부족). ${PAUSE_SLEEP} 초 뒤 다시 확인" | tee -a "${LOG}"
    sleep "${PAUSE_SLEEP}"; quick=0
done
exit "${rc}"
