#!/bin/bash
# JEPA_SCORE 측정 → ${out_dir}/scores.jsonl (한 줄 = 항목 하나; 끊기면 같은 명령으로 이어서)
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
set_log "${out_dir}/log"
run -m utils_local.jepa_score_imagenet64.measure \
    --data "${DATA}" --data_root "${data_root}" --split "${SPLIT}" \
    --model_key "${model_key}" --out "${out_dir}" --device "${DEVICE}" \
    --T "${T}" --stride "${STRIDE}" --batch_size "${BATCH}" --jac_chunk "${JAC_CHUNK}" --svd "${SVD}" --eps "${EPS}" \
    --num_per_class "${NUM_PER_CLASS}" --limit "${LIMIT}"
