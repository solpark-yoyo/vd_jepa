#!/bin/bash
# phy_aware/vjs ours: aprx_vjs — 근사 VJS 보조 loss LoRA
# =====================================================================================================
# 목적: 근사 VJS 보조 loss LoRA 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/ours/aprx_vjs_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: wan22 · wan21 · cogvideox
# Run:  bash shells/offline/exp_main/phy_aware/vjs/ours/aprx_vjs.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"; case " wan22 wan21 cogvideox " in *" ${M} "*) ;; *) echo "[vjs/aprx_vjs] MODEL=${M} 는 없음 (있는 것: wan22 wan21 cogvideox)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/ours" && pwd -P)/aprx_vjs_${M}.sh" "$@"
# 생성 내용 sha256: ba31cb153e77bcb2d7d69475119fc3319727005a14935522de3d39a94e691982
