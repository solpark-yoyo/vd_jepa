#!/bin/bash
# ImageNet64 Top-k 그림·표 → ${out_dir}/topk (class 별 top 1·2·5, 전체 top 9·25·100, major = score 높음, minor = 낮음)
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
[[ "${DATA}" == imagenet64 ]] || die "02_topk.sh: DATA=imagenet64 only"
CLASS_KS="${CLASS_KS:-1,2,5}"; ALL_NS="${ALL_NS:-9,25,100}"
set_log "${out_dir}/log"
run -m utils_local.jepa_score_imagenet64.topk_grid \
    --scores "${out_dir}/scores.jsonl" --data_root "${data_root}" --split "${SPLIT}" \
    --out "${out_dir}/topk" --class_ks "${CLASS_KS}" --all_ns "${ALL_NS}"
