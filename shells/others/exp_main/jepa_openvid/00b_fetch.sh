#!/bin/bash
# 표본 목록 (00_sample.sh) 의 clip 을 HF nkp37/OpenVid-1M 의 zip 에서 clip 하나씩 받는다 (HTTP range, zip 전체는 받지 않음). GPU 는 쓰지 않는다.
#   bash shells/others/exp_main/jepa_openvid/00b_fetch.sh                  # sample_seed=0.csv 의 clip 전부 → 그 csv 가 있는 폴더 (datasets/openvid/jepa_sample/)
#   N=100 WORKERS=8 bash shells/others/exp_main/jepa_openvid/00b_fetch.sh   # 앞 100 개만, 동시에 8 개
#  range 읽기와 크기·CRC32 확인은 기존 utils_local/proxy/openvid_zip.py, clip 위치는 기존 index (datasets/openvid/zip_index.csv).
#  proxy 실험의 영상 기준 검사·교체는 하지 않는다 (무작위 표본이 바뀌지 않게). 끊기면 같은 명령 (있는 clip 은 건너뜀).
#  기록: research_log/jepa_openvid/fetch/fetch_log.csv (clip 마다 한 줄, sha256), fetch_summary.json, 이 shell 의 로그.
source "$(dirname "${BASH_SOURCE[0]}")/_cfg.sh"
SEED="${SEED:-0}"; SAMPLE_CSV="${SAMPLE_CSV:-datasets/openvid/jepa_sample/sample_seed=${SEED}.csv}"   # 00_sample.sh 와 같은 이름
INDEX="${INDEX:-datasets/openvid/zip_index.csv}"; N="${N:-0}"; WORKERS="${WORKERS:-4}"
FETCH_LOG_DIR="${FETCH_LOG_DIR:-research_log/jepa_openvid/fetch}"
set_log "${FETCH_LOG_DIR}"
run -m utils_local.jepa_score.openvid_fetch --list "${SAMPLE_CSV}" --index "${INDEX}" --out_dir "$(dirname "${SAMPLE_CSV}")" \
    --n "${N}" --workers "${WORKERS}" --log_dir "${FETCH_LOG_DIR}"
