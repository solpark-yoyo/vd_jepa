#!/bin/bash
# B28 몸통 (online·offline 공통): GRPO 용 VJS triplet DB. vjs_triplets_agree_pc.sh 가 TODO_*·B20_* (B20 과 같은 값)·B28_* 를 정하고 source.
#   선행: B20 (영상·정확 VJS·순위). B21 의 VideoPhy PC 가 있으면 라벨 일치율을 같이 적음 (없으면 B28_NEED_PC=1 일 때 멈춤, 0 이면 일치율 비움).
#   ① u_mag (b5_metrics, CLIP 없이 physics 지표만; 끝난 video 는 건너뜀) ② b28_triplets build (CPU): 같은 prompt 안 짝 → margin·u_mag 걸러 DB
#   폴더: DB = workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/vjs_triplets/<setting>_m<margin>_u<umag>/{triplets.jsonl, db_conf.json}
#     (학습 data 캐시), 요약 vjs_rank/eval/physical_aware/vjs_triplet/<N>/m<margin>_u<umag>/{b28_summary.json, b28_pairs.csv}, u_mag vjs_rank/eval/physical_aware/pgml_metrics/<N>/
#     판정 …/_runs/physical_aware/B28/eval/B28.json. GRPO 학습은 이 TODO 밖.
#   이어 하기: 같은 명령 (u_mag 은 끝난 video 를 건너뜀, DB 는 매번 다시 계산).
B28_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${B28_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_ID}")" || exit 2
TODO_LAYOUT=erc
source "${B28_SH_DIR}/_todo.sh"
need_ori
# 1. [Parser]
source "${B28_SH_DIR}/_gen_rank_frame.sh"; source "${B28_SH_DIR}/_stage.sh"
RANKS="${RANK_DIR}/b20_ranks.csv"; VPCSV="${EVAL_VP_DIR}/videophy_per_video.csv"
if [[ ! -f "${RANKS}" || ! -f "${RECORD_DIR}/b20_cond.txt" ]]; then
  [[ "${DRY_RUN}" == 1 ]] && echo "[B28] DRY_RUN: 선행 B20 결과 없음 (${RANKS#"${ROOT}"/}) — 명령 조립만" >&2 \
    || die "선행 B20 결과 없음: ${RANKS} (먼저 같은 B20_* 값으로 exp_add/vjs_phy/full_vjs_and_wmreward_track_pc.sh)" 3
elif [[ "$(< "${RECORD_DIR}/b20_cond.txt")" != "${B20_COND_TXT}" ]]; then
  die "B20 의 조건 (${RECORD_DIR}/b20_cond.txt) 이 지금 B20_* 값과 다름" 2
fi
[[ "${B28_NEED_PC}" == 0 || "${B28_NEED_PC}" == 1 ]] || die "B28_NEED_PC 는 0|1" 2
if [[ ! -f "${VPCSV}" && "${DRY_RUN}" != 1 ]]; then
  [[ "${B28_NEED_PC}" == 1 ]] && die "B21 의 VideoPhy PC 없음: ${VPCSV} (먼저 exp_add/vjs_phy/full_vjs_and_wmreward_track_pc.sh, 또는 B28_NEED_PC=0)" 3
  echo "[B28] VideoPhy PC 없음 → 라벨 일치율은 비움 (B28_NEED_PC=0)" | tee -a "${LOG}"; VPCSV=""
fi   # 영상마다 PC 가 다 있는지는 b28_triplets --need_pc 가 확인 (Codex r1)
DB_DIR="$(wd_data "${CKPT}" vjs_triplets "${SETTING}_m${B28_MARGIN_STD}_u${B28_UMAG_REL}")" || die "DB 폴더 이름 실패" 2
TAG="m${B28_MARGIN_STD}_u${B28_UMAG_REL}"   # 걸러내기 설정마다 요약·시간 기록을 따로 (Codex r1)
SUM_DIR="$(wd_eval "${MDIR}" vjs_triplet "${SETTING}")/${TAG}"; ST="${RECORD_DIR}/b28_stage_times_${TAG}.csv"
echo "[B28] (${MODE}) ${SETTING} | margin ${B28_MARGIN_STD}·σ_prompt, u_mag 상대 차 ≤ ${B28_UMAG_REL} | DB ${DB_DIR#"${ROOT}"/}" | tee -a "${LOG}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 2. [Run]
stage b20_fp 0 "${PYC[@]}" -m utils_local.physical_aware.b20_rank fp --list "${G}/list.csv" --vjs "${VJS_DIR}" --check_only 1 \
    || die "B20 의 영상이 VJS 를 잰 뒤 바뀜 (영상 지문 다름; B20 을 다시)" 2
stage umag 1 "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${G}" --out "${MET_FILE}" --max_frames "${B20_GEN_T}" --clip_model "" \
    --batch_size "${B28_MET_BATCH}" || die "u_mag 실패 (같은 명령으로 이어서)"
stage build 0 "${PYC[@]}" -m utils_local.physical_aware.b28_triplets build --ranks "${RANKS}" --list "${G}/list.csv" --metrics "${MET_FILE}" \
    --videophy "${VPCSV}" --db_dir "${DB_DIR}" --eval_dir "${SUM_DIR}" --margin_std "${B28_MARGIN_STD}" --umag_rel "${B28_UMAG_REL}" \
    --need_pc "${B28_NEED_PC}" --n_perm "${B28_N_PERM}" || die "DB 만들기 실패 (2 = 같은 DB 폴더에 다른 설정·입력, 3 = PC·u_mag 이 빠짐)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${SUM_DIR}/b28_summary.json"; EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$("${PY}" - "${J}" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))["stages"]
f = lambda x: "n/a" if x is None else f"{x:.3f}"
print(" → ".join(f"{k} {v['n_pairs']} 짝 (PC 일치 {v['agree']}/{v['agree'] + v['disagree']} = {f(v['rate'])}, 순열 p {f(v['perm_p'])}, 이항 p (참고) {f(v['binom_p'])})" for k, v in s.items()))
PY
)"
finish "예" "$(cat "${J}")" "DB 구축 | ${msg}" "${J}" "${SUM_DIR}/b28_pairs.csv" "${DB_DIR}/triplets.jsonl" "${ST}"
