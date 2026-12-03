#!/bin/bash
# major (score 높음)·minor (낮음) video 그림·표 → ${out_dir}/topk (scores_sorted.csv, top{n}_{major,minor}.csv · _sheet.png · .gif). GPU 안 씀.
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
NS="${NS:-9,25}"; THUMB="${THUMB:-96}"; SHEET_FRAMES="${SHEET_FRAMES:-8}"
set_log "${out_dir}/log"
run -m utils_local.jepa_score.topk_video --scores_dir "${out_dir}" --data_root "${data_root}" --model_key "${model_key}" \
    --out "${out_dir}/topk" --ns "${NS}" --thumb "${THUMB}" --sheet_frames "${SHEET_FRAMES}" --gif_fps "${FPS}"
