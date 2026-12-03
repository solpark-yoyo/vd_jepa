#!/bin/bash
# Fetch the fixed OpenVid list into datasets/openvid/train_64k with the existing range fetcher (no GPU).
# Resume: run the same command; clips already there are skipped. N=8 fetches only the first 8.
ROOT=/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0
HERE="${ROOT}/research_log/physical_aware/fetch_openvid_64k"
PY="${HOME}/anaconda3/envs/vd/bin/python"
LIST="${HERE}/list_64000_T121_seed0.csv"
cd "${ROOT}" || exit 1
export PYTHONPATH="${ROOT}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES=
"${PY}" "${HERE}/select_list.py" datasets/openvid/OpenVid-1M.csv datasets/openvid/zip_index.csv "${LIST}" 64000 121 0 || exit 1
[[ "${SELECT_ONLY:-0}" == 1 ]] && exit 0
rc=1
for pass in $(seq 1 "${PASSES:-30}"); do
  echo "[run_fetch] pass ${pass} $(date '+%F %T')"
  "${PY}" -m utils_local.jepa_score.openvid_fetch --list "${LIST}" --index datasets/openvid/zip_index.csv \
    --out_dir datasets/openvid/train_64k --n "${N:-0}" --workers "${WORKERS:-8}" --log_dir "${HERE}/log" --min_free_gib 500
  rc=$?
  [[ ${rc} == 0 || ${rc} == 130 ]] && break
  sleep 300
done
echo "[run_fetch] end rc=${rc} $(date '+%F %T')"
exit "${rc}"
