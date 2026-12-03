#!/bin/bash
# main_table_wan21
# run_main
# =====================================================================================================
# Exp: main_results / physical_aware — 논문 본 표 (Wan2.1-T2V-1.3B, online): baseline = 원본 · PhysVid, ours = base · aprx_vjs · vjs_rw_temporal · vjs_infonce · vjs_infonce_temporal
#   제외 (사용자 지정 2026-11-18): VideoREPA · PGML · PGML-trans · lpmc_trans · vjs_rw
#   순서: 학습 clip VJS 측정 (vjs_infonce* 입력) → method 학습·VideoPhy → VideoPhy-2 · PhyGenBench (자기 prompt 로 따로 생성) → 표
# Run:     bash shells/online/exp_main/_all/main_table_wan21.sh   (끊기면 같은 명령)     아주 짧게: SMOKE=1 …     Dry-run: DRY_RUN=1 …
# 표:      workdir/Wan2.1-T2V-1.3B-Diffusers/_tables/physical_aware/videophy/<setting>/main/main_table.*
# =====================================================================================================
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; METHODS="baseline physvid base aprx_vjs vjs_rw_temporal vjs_infonce vjs_infonce_temporal"; FAILED=(); TO=(); [[ "${SMOKE:-0}" == 1 ]] && TO=(timeout "${SMOKE_MAX_MIN:-15}m")
echo "===== 학습 clip VJS 측정"; B9_RW_ONLY=1 "${TO[@]}" bash "${D}/../_rows/ours/vjs_rw_temporal_wan21.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; echo "[main] VJS 측정 실패" >&2; exit 1; }
for m in ${METHODS}; do
  case "${m}" in baseline|physvid|base) g=baselines;; *) g=ours;; esac
  echo "===== ${m}"; "${TO[@]}" bash "${D}/../_rows/${g}/${m}_wan21.sh" || { rc=$?; [[ ${rc} == 130 ]] && { echo "[main] 중단 (같은 명령으로 이어서)"; exit 130; }; FAILED+=("${m}"); }
done
ONLY="${METHODS}" bash "${D}/extra_benches_wan21.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; FAILED+=(bench); }
ROWS="${METHODS// /,}" bash "${D}/make_full_table_wan21.sh" || FAILED+=(table)
(( ${#FAILED[@]} == 0 )) || { echo "[main] 실패: ${FAILED[*]} (같은 명령으로 다시)"; exit 1; }
echo "[Done] run_main_wan21 (online)"
