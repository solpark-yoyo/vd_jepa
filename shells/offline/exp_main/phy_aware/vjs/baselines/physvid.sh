#!/bin/bash
# phy_aware/vjs baseline: physvid — PhysVid 공개 가중치
# =====================================================================================================
# 목적: PhysVid 공개 가중치 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/baselines/physvid_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: wan21
# Run:  bash shells/offline/exp_main/phy_aware/vjs/baselines/physvid.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan21}"; case " wan21 " in *" ${M} "*) ;; *) echo "[vjs/physvid] MODEL=${M} 는 없음 (있는 것: wan21)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/baselines" && pwd -P)/physvid_${M}.sh" "$@"
# 생성 내용 sha256: 9335e2f5809ef745ef5aba00817c4809adfde8f605526ee6f34be9ec1196def0
