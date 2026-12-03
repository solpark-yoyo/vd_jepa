#!/bin/bash
# 상태 점검 (읽기만): ARIS /monitor-experiment 순서 = 1 실행 중인 것 (screen·tmux·프로세스·GPU·watchdog) → 2 로그 끝 → 3 결과 표 → 4 이상 표시
#   bash shells/others/check/monitor.sh                       # workdir/jepa_score 아래 모든 run
#   RUNS="<run 폴더> <run 폴더>" bash shells/others/check/monitor.sh
source "$(dirname "${BASH_SOURCE[0]}")/../exp_main/jepa_openvid/_cfg.sh" > /dev/null
#   TIMING_CSV=workdir/jepa_score/timing_all.csv bash shells/others/check/monitor.sh   # 모든 run 의 timing.csv 를 한 파일로만
RUNS="${RUNS:-workdir/jepa_score}"; LOG_LINES="${LOG_LINES:-30}"; TIMING_CSV="${TIMING_CSV:-}"
# shellcheck disable=SC2086
run -m utils_local.check.monitor --runs ${RUNS} --log_lines "${LOG_LINES}" ${TIMING_CSV:+--merge_timing "${TIMING_CSV}"}
