#!/bin/bash
# rw_shards "<GPU 번호들>" <out 폴더> <list.csv> <python> <measure 명령 …>: 학습 clip 정확 VJS 를 GPU 마다 나눠 재고 scores.jsonl 로 합침. 하나가 실패하면 나머지를 끊고 실패를 돌려줌.
rw_shards() {
  local -a gs ps=(); read -r -a gs <<< "$1"; local out="$2" list="$3" py="$4" k rc=0 r; shift 4
  for ((k = 0; k < ${#gs[@]}; k++)); do CUDA_VISIBLE_DEVICES="${gs[k]}" "$@" --out "${out}" --shard_id "${k}" --num_shards "${#gs[@]}" & ps+=($!); done
  for k in "${ps[@]}"; do wait "${k}"; r=$?; if (( r != 0 && rc == 0 )); then rc="${r}"; kill "${ps[@]}" 2> /dev/null; fi; done
  (( rc == 0 )) || return "${rc}"
  env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${py}" -m utils_local.jepa_score.merge_scores --dir "${out}" --list "${list}"
}
