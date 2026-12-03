#!/bin/bash
# phy_aware/spectral: 영역 전체 — 주파수·위상 기반 motion loss
# =====================================================================================================
# 목적: spectral 영역 baseline·ours 행을 같은 조건으로 학습 → 생성 → 평가하고 영역 표를 만듦
# 행:   _all/all_methods_<MODEL>.sh (ONLY, ALL_SKIP_TABLE=1; 학습 설정·GPU pool 을 같이 씀) + 그 목록 밖 행은 _rows 직접 → make_table.sh
# Run:  bash shells/offline/exp_main/phy_aware/spectral/run_all.sh            (MODEL=wan22 기본 · wan21 · cogvideox)    Dry-run: DRY_RUN=1 …    끊기면 같은 명령 (끝난 단위는 resume 으로 건너뜀)
# 생성: utils_local/check/split_vs_shells_261120.py (손으로 고치면 다음 생성에서 덮지 않음)
# =====================================================================================================
set -o pipefail
M="${MODEL:-wan22}"; D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; rc=0
case "${M}" in
  wan22) ONLY_='baseline base pgml pgml_trans lpmc_trans'; DIRECT_='';;
  wan21) ONLY_='baseline base pgml pgml_trans lpmc_trans'; DIRECT_='';;
  cogvideox) ONLY_='baseline base pgml pgml_trans lpmc_trans'; DIRECT_='';;
  *) echo "[spectral/run_all] MODEL=${M} 는 없음" >&2; exit 2;;
esac
if [[ -n "${ONLY_}" ]]; then ONLY="${ONLY_}" ALL_SKIP_TABLE=1 bash "${D}/../../_all/all_methods_${M}.sh" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }; fi
for x in ${DIRECT_}; do bash "${D}/../../_rows/${x}_${M}.sh" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }; done
MODEL="${M}" bash "${D}/make_table.sh" || rc=1
(( rc == 0 )) && echo "[Done] phy_aware/spectral/run_all (${M})" || echo "[phy_aware/spectral/run_all] 일부 실패 (같은 명령으로 다시)"
exit "${rc}"
# 생성 내용 sha256: 84750c3fca2dfcfc2f17da3aa700b5a5bf6a45fe915432443e1f541a2620510a
