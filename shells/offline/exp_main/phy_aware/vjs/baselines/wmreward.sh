#!/bin/bash
# phy_aware/vjs baseline: wmreward — WMReward Best-of-N (base 생성 뒤)
# =====================================================================================================
# 목적: WMReward Best-of-N (base 생성 뒤) 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/baselines/wmreward_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: wan22
# Run:  bash shells/offline/exp_main/phy_aware/vjs/baselines/wmreward.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"; case " wan22 " in *" ${M} "*) ;; *) echo "[vjs/wmreward] MODEL=${M} 는 없음 (있는 것: wan22)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/baselines" && pwd -P)/wmreward_${M}.sh" "$@"
# 생성 내용 sha256: f351cb2fe8068d75120f81db6197664d9a4f534522b62fa87d99ab2a994fbf0f
