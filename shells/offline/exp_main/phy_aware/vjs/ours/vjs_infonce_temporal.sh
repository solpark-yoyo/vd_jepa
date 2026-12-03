#!/bin/bash
# phy_aware/vjs ours: vjs_infonce_temporal — VJS InfoNCE (temporal) LoRA
# =====================================================================================================
# 목적: VJS InfoNCE (temporal) LoRA 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/ours/vjs_infonce_temporal_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: wan22 · wan21 · cogvideox
# Run:  bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_infonce_temporal.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"; case " wan22 wan21 cogvideox " in *" ${M} "*) ;; *) echo "[vjs/vjs_infonce_temporal] MODEL=${M} 는 없음 (있는 것: wan22 wan21 cogvideox)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/ours" && pwd -P)/vjs_infonce_temporal_${M}.sh" "$@"
# 생성 내용 sha256: 194cb5f093efe80a7c359bbc87c197cba2bfef24bf3f03b92fe47262d9c7876e
