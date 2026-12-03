#!/bin/bash
# phy_aware/vjs: 영역 전체 — V-JEPA score (VJS) 기반 loss·reward
# =====================================================================================================
# 목적: vjs 영역 baseline·ours 행을 같은 조건으로 학습 → 생성 → 평가하고 영역 표를 만듦
# 행:   _all/all_methods_<MODEL>.sh (ONLY, ALL_SKIP_TABLE=1; 학습 설정·GPU pool 을 같이 씀) + 그 목록 밖 행은 _rows 직접 → make_table.sh
# Run:  bash shells/offline/exp_main/phy_aware/vjs/run_all.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
set -o pipefail
M="${MODEL:-wan22}"; D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; rc=0
case "${M}" in
  wan22) ONLY_='baseline base videorepa wmreward aprx_vjs vjs_rw vjs_rw_temporal vjs_infonce vjs_infonce_temporal vjs_draft'; DIRECT_='';;
  wan21) ONLY_='baseline base videorepa physvid aprx_vjs vjs_rw vjs_rw_temporal vjs_infonce vjs_infonce_temporal'; DIRECT_='';;
  cogvideox) ONLY_='baseline base videorepa videorepa_released aprx_vjs vjs_rw vjs_rw_temporal vjs_infonce vjs_infonce_temporal'; DIRECT_='';;
  *) echo "[vjs/run_all] MODEL=${M} 는 없음" >&2; exit 2;;
esac
if [[ -n "${ONLY_}" ]]; then ONLY="${ONLY_}" ALL_SKIP_TABLE=1 bash "${D}/../../_all/all_methods_${M}.sh" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }; fi
for x in ${DIRECT_}; do bash "${D}/../../_rows/${x}_${M}.sh" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }; done
MODEL="${M}" bash "${D}/make_table.sh" || rc=1
(( rc == 0 )) && echo "[Done] phy_aware/vjs/run_all (${M})" || echo "[phy_aware/vjs/run_all] 일부 실패 (같은 명령으로 다시)"
exit "${rc}"
# 생성 내용 sha256: d5de908748c4f899f92d9ab6085beb3e34d1379e2e83275f02c71a9959d5a47d
