#!/bin/bash
# phy_aware/vjs: 표 — V-JEPA score (VJS) 기반 loss·reward
# =====================================================================================================
# 목적: vjs 영역 baseline·ours 행만 한 표로 (끝난 행만; CPU)
# 표:   _all/make_full_table_<MODEL>.sh 에 ROWS·TBL_TAG=vjs (workdir/…/_tables/physical_aware/videophy/<setting>/main/vjs/)
# Run:  bash shells/offline/exp_main/phy_aware/vjs/make_table.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
M="${MODEL:-wan22}"
case "${M}" in
  wan22) ROWS_=baseline,base,videorepa,wmreward,aprx_vjs,vjs_rw,vjs_rw_temporal,vjs_infonce,vjs_infonce_temporal,vjs_draft;;
  wan21) ROWS_=baseline,base,videorepa,physvid,aprx_vjs,vjs_rw,vjs_rw_temporal,vjs_infonce,vjs_infonce_temporal;;
  cogvideox) ROWS_=baseline,base,videorepa,videorepa_released,aprx_vjs,vjs_rw,vjs_rw_temporal,vjs_infonce,vjs_infonce_temporal;;
  *) echo "[vjs/make_table] MODEL=${M} 는 없음" >&2; exit 2;;
esac
ROWS="${ROWS:-${ROWS_}}" TBL_TAG="vjs" exec bash "$(cd "$(dirname "${BASH_SOURCE[0]}")/../../_all" && pwd -P)/make_full_table_${M}.sh" "$@"
# 생성 내용 sha256: 647dddb3e3821ced1cdabdb39c2104919883fa03cfbbef26cc060922ed1a7360
