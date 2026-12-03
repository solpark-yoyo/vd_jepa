#!/bin/bash
# extra_benches_wan21
# run_bench
# VideoPhy-2 · PhyGenBench 평가 (wan21, offline): 학습이 끝난 method 마다 벤치마크 자기 prompt 로 영상을 따로 생성해 평가 (all_methods_wan21.sh 가 부름)
# Run: bash shells/offline/exp_main/_all/extra_benches_wan21.sh     아주 짧게: SMOKE=1 …     Dry-run: DRY_RUN=1 …     일부만: ONLY="base vjs_rw"
BENCH_MODEL=wan21; FRONT_MODE=offline
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
source "$(wd_shell common/physical_aware/bench_all.sh)" "$@"
