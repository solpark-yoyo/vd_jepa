#!/bin/bash
# phy_aware/spectral: 표 — 주파수·위상 기반 motion loss
# =====================================================================================================
# 목적: spectral 영역 baseline·ours 행만 한 표로 (끝난 행만; CPU)
# 표:   _all/make_full_table_<MODEL>.sh 에 ROWS·TBL_TAG=spectral (workdir/…/_tables/physical_aware/videophy/<setting>/main/spectral/)
# Run:  bash shells/offline/exp_main/phy_aware/spectral/make_table.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"
case "${M}" in
  wan22) ROWS_=baseline,base,pgml,pgml_trans,lpmc_trans;;
  wan21) ROWS_=baseline,base,pgml,pgml_trans,lpmc_trans;;
  cogvideox) ROWS_=baseline,base,pgml,pgml_trans,lpmc_trans;;
  *) echo "[spectral/make_table] MODEL=${M} 는 없음" >&2; exit 2;;
esac
ROWS="${ROWS:-${ROWS_}}" TBL_TAG="spectral" exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../_all" && pwd -P)/make_full_table_${M}.sh" "$@"
# 생성 내용 sha256: daf8e3ce665f898368e56dd00be1fe8d5f74b2410c8f6f585801d8015d5059cf
