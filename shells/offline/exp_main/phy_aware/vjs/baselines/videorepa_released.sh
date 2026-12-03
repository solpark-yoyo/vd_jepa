#!/bin/bash
# phy_aware/vjs baseline: videorepa_released — VideoREPA 공개 LoRA
# =====================================================================================================
# 목적: VideoREPA 공개 LoRA 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/baselines/videorepa_released_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: cogvideox
# Run:  bash shells/offline/exp_main/phy_aware/vjs/baselines/videorepa_released.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-cogvideox}"; case " cogvideox " in *" ${M} "*) ;; *) echo "[vjs/videorepa_released] MODEL=${M} 는 없음 (있는 것: cogvideox)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/baselines" && pwd -P)/videorepa_released_${M}.sh" "$@"
# 생성 내용 sha256: b001f6f553ed69fb95f9bb085c01cc244cc1cfbbd80649cb31dd71066116fe25
