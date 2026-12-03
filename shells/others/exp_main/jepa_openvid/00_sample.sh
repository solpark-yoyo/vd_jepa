#!/bin/bash
# OpenVid-1M 무작위 표본 목록 → ${SAMPLE_CSV} (seed 와 파일 이름만으로 정해지는 순서의 앞 N 개; N 을 늘리면 앞부분은 그대로)
#   OPENVID_CSV=<OpenVid-1M.csv> N=1000 bash shells/others/exp_main/jepa_openvid/00_sample.sh
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
OPENVID_CSV="${OPENVID_CSV:?OPENVID_CSV=<OpenVid-1M.csv 경로>}"; N="${N:?N=<표본 크기>}"; SEED="${SEED:-0}"
SAMPLE_CSV="${SAMPLE_CSV:-datasets/openvid/jepa_sample/sample_seed=${SEED}.csv}"
ELIGIBLE="${ELIGIBLE:-1}"                               # 1 = clip window (T x frame 간격) 가 들어가는 clip 만
run -m utils_local.jepa_score.openvid_sample --csv "${OPENVID_CSV}" --out "${SAMPLE_CSV}" \
    --n "${N}" --seed "${SEED}" --T "${T}" --fps "${FPS}" --eligible "${ELIGIBLE}"
