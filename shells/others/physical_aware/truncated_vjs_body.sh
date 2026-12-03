#!/bin/bash
# truncated VJS 대 full VJS 몸통 (online·offline 공통; 261201 meeting TODO "[vd_jepa: main] leading sgv"). 진입 shell 이 TODO_*·TV_* 를 정하고 source.
#   CPU 만 (GPU 측정은 입력 실험이 끝낸 것을 읽음). DB 마다 (TV_DBS):
#     openvid        ← TV_LS_KEY (leading sgv 실험 결과 key) 의 record/openvid/{list.csv, vjs/, clips/}, eval/openvid/videophy/videophy_per_video.csv
#                      (+ TV_WM_KEY 실험의 record/openvid/wmreward/scores.jsonl 이 있으면 WMReward)
#     intphys2       ← 같은 실험의 intphys2 (장면마다 하나; 비교 A 만)
#     intphys2_pairs ← TV_PAIRS_KEY (leading_sgv_intphys2_pairs.sh) 의 intphys2 (장면 × Possible·Impossible 짝; 비교 A + B)
#     gen            ← TV_GEN_SCORES (measure --save_sv 1 출력) · TV_GEN_VIDEOPHY (videophy_per_video.csv) 가 있을 때만 더함
#                      (+ 있으면 TV_GEN_LIST · TV_GEN_WMREWARD (wmreward_bon scores.jsonl) · TV_GEN_MOTION (b5_metrics jsonl) · TV_GEN_VIDEOS (움직임 계산용 영상 폴더))
#   ① truncated_vjs motion (CPU, batch TV_MOTION_BATCH, 이어 하기): VJS 가 본 구간 영상 → record/<db>/motion.jsonl (TV_<DB>_MOTION 을 주면 그것)
#   ② truncated_vjs db (CPU): 비교 A·B·why → eval/<db>/truncvjs_{rows,videos}.csv · truncvjs_metrics.json (같은 입력·설정이면 건너뜀)
#   ③ truncated_vjs table (CPU): DB × 점수 표, k 는 TV_SELECT_DB 에서만 고름 → results/truncated_vjs_beats_full_vjs.{csv,json}
#   폴더 (분석 실험, wd_analysis): workdir/_analysis/physical_aware/<결과 key>/{results/, eval/<db>/, record/<db>/, record/stage_times.csv, record/log/}
TODO_LAYOUT=erc
unset TODO_RUN_DIR TODO_LEGACY_ROOT   # 결과 자리는 wd_analysis <결과 key> 만 (밖에서 준 경로·옛 자리로 쓰지 않게; Codex r2·batch r16)
export WD_TOPIC=physical_aware   # 결과 자리 topic 고정 (env 로 workdir 밖을 가리키지 않게; Codex sv r8)
TV_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
TODO_RUN_LOCK=.run.lock   # 같은 결과 폴더를 두 실행이 함께 쓰지 않게: _todo.sh 가 log·상태 파일을 쓰기 전에 잡음 (2026-11-27)
source "${TV_SH_DIR}/_todo.sh" || exit 1
source "${TV_SH_DIR}/_stage.sh"
# 1. [Parser]
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"; ST="${RECORD_DIR}/stage_times.csv"
LS_DIR="$(wd_analysis "${TV_LS_KEY}")" || die "TV_LS_KEY 이름이 규칙에 안 맞음: ${TV_LS_KEY}" 2
PAIRS_DIR="$(wd_analysis "${TV_PAIRS_KEY}")" || die "TV_PAIRS_KEY 이름이 규칙에 안 맞음: ${TV_PAIRS_KEY}" 2
WM_DIR=""; [[ -z "${TV_WM_KEY:-}" ]] || WM_DIR="$(wd_analysis "${TV_WM_KEY}")" || die "TV_WM_KEY 이름이 규칙에 안 맞음: ${TV_WM_KEY}" 2
DBS="${TV_DBS}"; [[ -n "${TV_GEN_SCORES:-}" && " ${DBS} " != *" gen "* ]] && DBS+=" gen"
DBS="$(tr ' ' '\n' <<< "${DBS}" | awk 'NF && !s[$0]++' | tr '\n' ' ')"   # 중복 없이 (Codex batch r10)
echo "[${TODO_ID}] (${MODE}) DB=${DBS} | k=${TV_KS} boot=${TV_N_BOOT} seed=${TV_SEED} | k 고르기 ${TV_SELECT_DB} | 입력 ${LS_DIR#"${ROOT}"/} · ${PAIRS_DIR#"${ROOT}"/}" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || { mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
  rm -f "${RESULTS_DIR}/truncated_vjs_beats_full_vjs.csv" "${RESULTS_DIR}/truncated_vjs_beats_full_vjs.json"; }   # 표는 매번 다시 (실패한 실행 뒤 옛 표가 남지 않게)
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 ${NICE:+nice -n "${NICE}"} "${PY}")
need() { [[ -e "$1" || "${DRY_RUN}" == 1 ]] || die "입력 없음: $1 → $2 를 먼저 (끝난 뒤 같은 명령)" 3; }
need_cond() {   # need_cond <입력 실험 폴더> <낱말들> <설명>: record/condition.txt 에 낱말이 모두 있어야 함 (입력 설정 검증; Codex r1)
  [[ "${DRY_RUN}" == 1 || -z "$2" ]] && return 0
  local c="$1/record/condition.txt" w
  [[ -f "${c}" ]] || die "입력 설정 파일 없음: ${c} → $3 를 먼저" 3
  for w in $2; do grep -qxF -- "${w}" <<< "$(tr ' ' '\n' < "${c}")" || die "입력 설정이 다름: ${c} 에 '${w}' 가 없음 ($3; TV_*_NEED 로 바꿀 수 있음)" 2; done
}
# 2. [Run]
DB_OUTS=()
for db in ${DBS}; do
  LIST=""; WM=""; MOT=""; VID=""; MCD=""; EXP=()
  case "${db}" in
    openvid|intphys2)
      ds="${db}"; SRC="${LS_DIR}"; SCO="${SRC}/record/${ds}/vjs"; VP="${SRC}/eval/${ds}/videophy/videophy_per_video.csv"
      LIST="${SRC}/record/${ds}/list.csv"; VID="${SRC}/record/${ds}/clips"; FROM="${TV_LS_KEY} 실험"; EXP=(--family "${ds}" --expect_n "${TV_EXPECT_N}")
      # WMReward (why 2): 같은 영상에 WMReward 를 잰 실험 (TV_WM_KEY) 의 record/<ds>/wmreward/scores.jsonl 이 있으면 씀 (없으면 why 2 없이)
      #   출처 대조 (Codex r2): 그 실험의 record/condition.txt 가 공개 DB 를 이 TV_LS_KEY 에서 읽고 (open_db=) WMReward 를 VJS 구간 영상에서 잼
      #   ("on vjs clip") 이고, WMReward 가 구간 영상 (clips.json) 보다 나중에 쓰였을 때만. 아니면 WMReward 없이 (경고).
      WF="${WM_DIR:+${WM_DIR}/record/${ds}/wmreward/scores.jsonl}"; WC="${WM_DIR}/record/condition.txt"; CJ="${SRC}/record/${ds}/clips/clips.json"
      if [[ -n "${WF}" && -f "${WF}" ]]; then
        if grep -qxF "open_db=${TV_LS_KEY}" <<< "$(tr ' ' '\n' < "${WC}" 2>/dev/null)" && grep -q "^wmreward=.* on vjs clip$" "${WC}" 2>/dev/null \
           && [[ -f "${CJ}" && "${WF}" -nt "${CJ}" ]]; then WM="${WF}"
        else echo "[${TODO_ID}] 경고: ${db} WMReward (${WF#"${ROOT}"/}) 의 출처가 이 입력과 맞는지 확인 못 함 → why 2 없이" | tee -a "${LOG}"; fi
      fi;;
    intphys2_pairs)
      SRC="${PAIRS_DIR}"; SCO="${SRC}/record/intphys2/vjs"; VP="${SRC}/eval/intphys2/videophy/videophy_per_video.csv"
      LIST="${SRC}/record/intphys2/list.csv"; VID="${SRC}/record/intphys2/clips"; FROM="${TV_PAIRS_KEY} 실험 (IntPhys 2 짝)"
      EXP=(--family intphys2 --expect_n "$(( 2 * TV_EXPECT_PAIRS ))" --expect_pairs "${TV_EXPECT_PAIRS}");;
    gen)
      SCO="${TV_GEN_SCORES}"; VP="${TV_GEN_VIDEOPHY:?TV_GEN_SCORES 를 주면 TV_GEN_VIDEOPHY 도 (videophy_per_video.csv)}"
      LIST="${TV_GEN_LIST:-}"; WM="${TV_GEN_WMREWARD:-}"; MOT="${TV_GEN_MOTION:-}"; VID="${TV_GEN_VIDEOS:-}"; FROM="생성 DB (TV_GEN_*)"
      EXP=(--family gen --expect_n "${TV_GEN_EXPECT_N:-0}");;
    *) die "TV_DBS 는 openvid · intphys2 · intphys2_pairs: ${db}" 2;;
  esac
  for f in "${SCO}/sv" "${VP}" ${LIST:+"${LIST}"} ${WM:+"${WM}"} ${MOT:+"${MOT}"}; do need "${f}" "${FROM}"; done
  case "${db}" in openvid|intphys2) need_cond "${LS_DIR}" "${TV_LS_NEED:-}" "${FROM}";; intphys2_pairs) need_cond "${PAIRS_DIR}" "${TV_PAIRS_NEED:-}" "${FROM}";; esac
  # PC 를 잰 구간 영상의 manifest (leading sgv 입력): VJS 구간과 같은지 db 단계가 검사 (Codex batch r2; 생성 DB 는 TV_GEN_CLIPS_MANIFEST 를 주면)
  CMF=""; VFP=""; VSH=""; VPR=""
  case "${db}" in
    openvid|intphys2|intphys2_pairs) CMF="${VID}/clips.json"; VFP="$(dirname "${VID}")/videophy/videophy_fingerprint.json"; VSH="$(dirname "${VID}")/video_sha.json"; VPR="$(dirname "${VID}")/videophy/videophy_pc.csv"
      need "${CMF}" "${FROM} (clips.json)"; need "${VFP}" "${FROM} (VideoPhy 지문)";;
    gen) CMF="${TV_GEN_CLIPS_MANIFEST:-}"; VFP="${TV_GEN_VIDEOPHY_FP:-}"; VSH="${TV_GEN_VIDEO_SHA:-}"; VPR="${TV_GEN_VIDEOPHY_RECORD:-}"
      [[ -n "${VSH}" && -n "${VPR}" ]] || die "생성 DB 는 TV_GEN_VIDEO_SHA (VJS 를 잰 원본 sha, sgv_order fp 의 video_sha.json) 와 TV_GEN_VIDEOPHY_RECORD (videophy_pc.csv) 도 (Codex batch r17)" 2
      # 생성 DB 도 PC 를 잰 구간 영상 기록·VideoPhy 지문을 꼭 줘야 (VJS·PC 가 같은 영상·구간인지 대조; Codex batch r14)
      [[ -n "${CMF}" && -n "${VFP}" ]] || die "생성 DB 는 TV_GEN_CLIPS_MANIFEST (clips.json) 와 TV_GEN_VIDEOPHY_FP (videophy_fingerprint.json) 를 함께" 2
      [[ -z "${WM}" || -n "${VID}" ]] || die "TV_GEN_WMREWARD 는 TV_GEN_VIDEOS (WMReward 를 잰 영상 폴더; 지문 대조) 와 함께 (Codex batch r15)" 2
      need "${CMF}" "${FROM} (clips.json)"; need "${VFP}" "${FROM} (VideoPhy 지문)";;
  esac
  # 움직임을 밖에서 주기: TV_<DB>_MOTION (예 TV_OPENVID_MOTION, TV_INTPHYS2_PAIRS_MOTION; b5_metrics u_mag jsonl 등) — 주면 그 파일, 없으면 구간 영상에서 계산 (Codex batch r6)
  mv_="TV_${db^^}_MOTION"; [[ -n "${!mv_:-}" ]] && { MOT="${!mv_}"; MCD="${VID:?TV_<DB>_MOTION 은 그 영상 폴더 (지문 대조) 가 있는 DB 에서만}"; need "${MOT}" "${mv_}"; }   # 밖의 움직임도 줄의 src = 지금 영상 sha 여야 (Codex batch r17)
  ED="${EVAL_DIR}/${db}"; RD="${RECORD_DIR}/${db}"
  [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${ED}" "${RD}"
  if [[ -z "${MOT}" && -n "${VID}" && -n "${LIST}" ]]; then   # 움직임 (why 3) — 영상이 있을 때만 CPU 로
    need "${VID}" "${FROM} (구간 영상)"
    stage "motion_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.truncated_vjs motion --list "${LIST}" --videos_dir "${VID}" --out "${RD}/motion.jsonl" \
        --batch_size "${TV_MOTION_BATCH}" ${CMF:+--clips_manifest "${CMF}" --exclude_short "${TV_EXCLUDE_SHORT:-0}" --scores_dir "${SCO}"} || die "${db} 움직임 계산 실패 (같은 명령으로 이어서)"
    MOT="${RD}/motion.jsonl"; MCD="${VID}"
  fi
  stage "db_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.truncated_vjs db --name "${db}" --scores_dir "${SCO}" --videophy "${VP}" --out_dir "${ED}" \
      ${LIST:+--list "${LIST}"} ${WM:+--wmreward "${WM}"} ${MOT:+--motion "${MOT}"} ${CMF:+--clips_manifest "${CMF}" --exclude_short "${TV_EXCLUDE_SHORT:-0}"} ${CMF:+${VFP:+--videophy_fp "${VFP}"}} ${WM:+--wm_clips_dir "${VID}"} ${MCD:+--motion_clips_dir "${MCD}"} ${VSH:+--video_sha "${VSH}"} ${VPR:+--videophy_record "${VPR}"} --ks "${TV_KS}" --n_boot "${TV_N_BOOT}" --seed "${TV_SEED}" \
      --boot_batch "${TV_BOOT_BATCH}" "${EXP[@]}" || die "${db} 분석 실패 (값이 빠졌거나 표본 수가 다르면 입력 실험을 확인·이어서)" $?
  DB_OUTS+=("${ED}")
done
stage "table" 0 "${PYC[@]}" -m utils_local.physical_aware.truncated_vjs table --db_dirs "${DB_OUTS[@]}" --select_db "${TV_SELECT_DB}" --out_dir "${RESULTS_DIR}" \
    || die "표 실패" 3
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
T="${RESULTS_DIR}/truncated_vjs_beats_full_vjs.csv"
msg="$(awk -F, 'NR==1{for(i=1;i<=NF;i++)c[$i]=i; next} $c["score"]=="Full"||$c["is_selected"]==1{printf "%s %s ρ %s Δρ %s p_boot0 %s 짝 p %s; ", $c["db"], $c["score"], $c["rho"]==""?"-":sprintf("%.3f",$c["rho"]), $c["d_rho"]==""?"-":sprintf("%.3f",$c["d_rho"]), $c["p_boot0"]==""?"-":sprintf("%.3g",$c["p_boot0"]), $c["p_pair_perm"]==""?"-":sprintf("%.3g",$c["p_pair_perm"])}' "${T}")"
finish "완료" null "${msg:-표 없음}" "${T}" "${ST}"
