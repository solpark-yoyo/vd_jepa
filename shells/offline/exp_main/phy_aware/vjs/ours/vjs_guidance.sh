#!/bin/bash
# phy_aware/vjs ours: vjs_guidance — VJS guidance (학습 없음; 생성 설정이 따로라 표·run_all 에는 안 넣음)
# =====================================================================================================
# 목적: VJS guidance (학습 없음; 생성 설정이 따로라 표·run_all 에는 안 넣음) 를 학습 → 생성 → physical aware 평가 (VideoPhy·VideoPhy-2·PhyGenBench 등)
# 몸통: exp_main/_rows/ours/vjs_guidance_<MODEL>.sh (workdir·ckpt 경로는 그 행 shell 이 정함)   있는 MODEL: wan22
# Run:  bash shells/offline/exp_main/phy_aware/vjs/ours/vjs_guidance.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"; case " wan22 " in *" ${M} "*) ;; *) echo "[vjs/vjs_guidance] MODEL=${M} 는 없음 (있는 것: wan22)" >&2; exit 2;; esac
exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../../_rows/ours" && pwd -P)/vjs_guidance_${M}.sh" "$@"
# 생성 내용 sha256: f3a6d17da9f07c1baf452bd761c1de633bf12a3180e778fdf447891b05cfd96a
