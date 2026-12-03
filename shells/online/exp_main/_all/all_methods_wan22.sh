#!/bin/bash
# all_methods_wan22
# run_all
# Wan2.2-TI2V-5B 의 모든 method 를 차례로 → 표 (online). 끊기면 같은 명령 (끝난 단계는 각 shell 이 건너뜀). vjs_rw* 가 만든 VJS 측정을 vjs_infonce* 가 쓰므로 이 순서를 지킴.
# Run: bash shells/online/exp_main/_all/all_methods_wan22.sh     아주 짧게: SMOKE=1 … (method 당 최대 SMOKE_MAX_MIN 분, 기본 15)     Dry-run: DRY_RUN=1 …     일부만: ONLY="base vjs_rw"
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; FAILED=(); TO=(); [[ "${SMOKE:-0}" == 1 ]] && TO=(timeout "${SMOKE_MAX_MIN:-15}m")
for s in baselines/baseline baselines/base baselines/videorepa baselines/pgml baselines/pgml_trans ours/aprx_vjs ours/vjs_rw ours/vjs_rw_temporal ours/lpmc_trans ours/vjs_infonce ours/vjs_infonce_temporal \
    $(for x in ours/vjs_draft baselines/wmreward; do [[ -n "${ONLY:-}" && " ${ONLY} " == *" ${x##*/} "* ]] && printf '%s ' "${x}"; done); do   # 기본 목록 밖 행은 ONLY 로 이름을 줄 때만 (2026-11-20)
  n="${s##*/}"; [[ -z "${ONLY:-}" || " ${ONLY} " == *" ${n} "* ]] || continue
  echo "===== ${n}"; "${TO[@]}" bash "${D}/../_rows/${s}_wan22.sh" || { rc=$?; [[ ${rc} == 130 ]] && { echo "[all] 중단 (같은 명령으로 이어서)"; exit 130; }; FAILED+=("${n}"); }
done
bash "${D}/extra_benches_wan22.sh" || { rc=$?; [[ ${rc} == 130 ]] && exit 130; FAILED+=(bench); }
[[ "${ALL_SKIP_TABLE:-0}" == 1 ]] || bash "${D}/make_full_table_wan22.sh" || FAILED+=(table)
(( ${#FAILED[@]} == 0 )) || { echo "[all] 실패: ${FAILED[*]} (같은 명령으로 다시)"; exit 1; }
echo "[Done] run_all_wan (online)"
