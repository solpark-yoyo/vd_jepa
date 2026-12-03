#!/bin/bash
# VJS leading singular value 분석 몸통 (online·offline 공통; GT [보조 실험]). leading_sgv_orders_like_pc.sh 가 TODO_*·LS_* 를 정하고 source.
#   dataset 마다 (LS_DATASETS: openvid·intphys2) ① sgv_order pick (CPU): 영상 LS_N 개 + caption → record/<ds>/list.csv
#   ② jepa_score.measure (GPU, 영상마다 full VJS + singular value 전부 → record/<ds>/vjs/{scores.jsonl, sv/}; batch LS_BATCH, 잰 영상은 건너뜀)
#   ③ sgv_order clip (CPU): VJS 가 본 구간 (가운데 T/fps 초) 을 잘라 record/<ds>/clips/ → videophy_eval --bench videophy (GPU, VideoPhy PC 를 같은 구간에서; PC 공식 prompt 는 caption 을 안 씀 — caption 은 SA 용, OpenVid 공식 / IntPhys 2 는 metadata 고정 틀)
#   ④ sgv_order table (CPU): full VJS · 근사 top-k VJS (저장한 sv 로) 의 순서 대 PC 순서 (Kendall τ_b · Spearman ρ · NDCG@k) → eval/<ds>/sgv_order.*
#   폴더 (분석 실험, wd_analysis): workdir/_analysis/physical_aware/<결과 key>/{results/ (영상 없음), eval/<ds>/, record/<ds>/, record/stage_times.csv, record/log/}
#   이어 하기: measure·VideoPhy 는 끝난 영상을 건너뜀, 표는 매번 다시 (CPU). 목록이 이미 있으면 같은 설정일 때만 이어 함 (다르면 멈춤).
TODO_LAYOUT=erc
unset TODO_RUN_DIR   # 결과 자리는 wd_analysis <결과 key> 만 (Codex truncated r2)
export WD_TOPIC=physical_aware   # 결과 자리 topic 고정 (env 로 workdir 밖을 가리키지 않게; Codex sv r8)
LS_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
# 같은 결과 폴더를 두 실행이 함께 쓰지 않게 (GPU lock 은 GPU 마다라 다른 GPU 에서 같은 실험을 띄우면 못 막음; Codex n100 r1·r2): _todo.sh 가
#   log·상태 파일을 쓰기 전에 record/.run.lock 을 fd 8 로 잡음 (단계 process 도 물려받음; 못 잡으면 아무것도 안 쓰고 exit 2; 2026-11-27)
TODO_RUN_LOCK=.run.lock
source "${LS_SH_DIR}/_todo.sh" || exit 1
source "${LS_SH_DIR}/_stage.sh"
need_ori
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"; VP1="${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics"
for f in "${JM}/model.safetensors" "${VP1}/config.json"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${f}" 3; done
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"; ST="${RECORD_DIR}/stage_times.csv"
echo "[${TODO_ID}] (${MODE}) datasets=${LS_DATASETS} n=${LS_N} seed=${LS_SEED} | VJS T=${LS_T} fps=${LS_FPS} batch=${LS_BATCH} | k=${LS_KS} NDCG@${LS_NDCG_K}" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
[[ "${DRY_RUN}" == 1 || -z "${GPU_LOCK:-}" ]] || mkdir -p "$(dirname "${GPU_LOCK}")"   # flock 의 lock 파일 부모 (Codex r4)
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
COND="datasets=${LS_DATASETS} n=${LS_N} seed=${LS_SEED} T=${LS_T} fps=${LS_FPS} window=center pc_window=vjs_clip vjepa=${JM#"${ROOT}"/} videophy=${VP1#"${ROOT}"/}"
# OpenVid 후보 (2026-11-24): 기본 pilot_clips (이름 순 앞 n; 옛 condition.txt 그대로), LS_OV_POOL=jepa_sample 이면 길이 ≥ T/fps 초인 것 중 seed 무작위
LS_OV_POOL="${LS_OV_POOL:-pilot}"; LS_OV_MINSEC="$(awk -v t="${LS_T}" -v f="${LS_FPS}" 'BEGIN{printf "%g", t/f}')"
OV_PICK=(--openvid_pool "${LS_OV_POOL}"); [[ "${LS_OV_POOL}" == pilot ]] || { OV_PICK+=(--min_seconds "${LS_OV_MINSEC}"); COND+=" openvid_pool=${LS_OV_POOL} min_sec=${LS_OV_MINSEC}"; }
# dataset 마다 영상 수 (2026-11-24): LS_N_OPENVID · LS_N_INTPHYS2 (기본 LS_N), IntPhys 2 장면마다 하나 LS_IP_ONE_PER_SCENE (기본 0). 기본값이면 옛 condition.txt 그대로.
N_OPENVID="${LS_N_OPENVID:-${LS_N}}"; N_INTPHYS2="${LS_N_INTPHYS2:-${LS_N}}"; IP_ONE="${LS_IP_ONE_PER_SCENE:-0}"
[[ "${N_OPENVID}" == "${LS_N}" && "${N_INTPHYS2}" == "${LS_N}" ]] || COND+=" n_openvid=${N_OPENVID} n_intphys2=${N_INTPHYS2}"
[[ "${IP_ONE}" == 0 ]] || COND+=" intphys2_one_per_scene=${IP_ONE}"
# IntPhys 2 짝 (2026-11-25, truncated VJS 비교 B): LS_IP_PAIRS=1 이면 장면 N_INTPHYS2 개 × Possible·Impossible 짝 (영상 2 배). 기본 0 (옛 condition.txt 그대로).
IP_PAIRS="${LS_IP_PAIRS:-0}"; [[ "${IP_PAIRS}" == 0 ]] || COND+=" intphys2_pairs=${IP_PAIRS}"
if [[ "${DRY_RUN}" != 1 ]]; then
  if [[ -f "${RECORD_DIR}/condition.txt" ]]; then [[ "$(< "${RECORD_DIR}/condition.txt")" == "${COND}" ]] \
      || { echo "[${TODO_ID}] 오류: record/condition.txt 의 설정이 지금과 다름 → 섞지 않고 멈춤 (옛 결과 JSON 은 그대로 둠; Codex n100 r2)" | tee -a "${LOG}" >&2; exit 2; }
  else printf '%s\n' "${COND}" > "${RECORD_DIR}/condition.txt.tmp" && mv "${RECORD_DIR}/condition.txt.tmp" "${RECORD_DIR}/condition.txt"; fi
fi
# 2. [Run]
OUTS=()
for ds in ${LS_DATASETS}; do
  case "${ds}" in
    openvid)  DR="${ORI_DIR}/datasets/openvid";;
    intphys2) DR="${ORI_DIR}/datasets/IntPhys2/Main";;
    *) die "LS_DATASETS 는 openvid · intphys2: ${ds}" 2;;
  esac
  RD="${RECORD_DIR}/${ds}"; ED="${EVAL_DIR}/${ds}"; LIST="${RD}/list.csv"
  case "${ds}" in openvid) N_DS="${N_OPENVID}"; PICK_X=("${OV_PICK[@]}");; intphys2) N_DS="${N_INTPHYS2}"; PICK_X=(--one_per_scene "${IP_ONE}" --pairs "${IP_PAIRS}");; esac
  [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RD}" "${ED}"
  if [[ ! -f "${LIST}" ]]; then
    stage "pick_${ds}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order pick --dataset "${ds}" --data_root "${DR}" --n "${N_DS}" --seed "${LS_SEED}" --out "${LIST}" "${PICK_X[@]}" \
      || die "${ds} 목록 실패"
  fi
  stage "fp_${ds}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order fp --list "${LIST}" --data_root "${DR}" --out "${RD}/video_sha.json" \
      || die "${ds}: 원본 영상이 처음 잰 것과 다름 → 섞지 않고 멈춤 (record/${ds} 를 다른 이름으로 옮기고 같은 명령; 지우지 말 것)" 2
  stage "captions_${ds}" 0 "${PYC[@]}" -c 'import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1],encoding="utf-8")));t=sys.argv[2]+".tmp";f=open(t,"w",newline="",encoding="utf-8");w=csv.writer(f);w.writerow(["video","caption"]);[w.writerow([os.path.basename(x["video"]),x["caption"]]) for x in r];f.close();os.replace(t,sys.argv[2])' \
      "${LIST}" "${RD}/captions.csv" || die "${ds} caption 표 실패"
  stage "vjs_${ds}" 1 timeout --foreground "$(awk -v h="${LS_MAX_HOURS:-4}" 'BEGIN{printf "%d", h*3600}')" "${PYE[@]}" -m utils_local.jepa_score.measure --data_root "${DR}" --list "${LIST}" --model_key "${JM}" --out "${RD}/vjs" \
      --T "${LS_T}" --fps "${LS_FPS}" --window center --batch_size "${LS_BATCH}" --save_sv 1 --yield_gpu "${YIELD_GPU:-0}" --device "${DEVICE:-cuda}"
  rc=$?
  [[ ${rc} == 124 ]] && { finish "중단" null "${ds} full VJS 시간 상한 LS_MAX_HOURS=${LS_MAX_HOURS:-4} h (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 124; }
  [[ ${rc} == 130 || ${rc} == 143 ]] && { finish "중단" null "${ds} 신호로 멈춤 rc=${rc} (같은 명령으로 이어서)" "${RECORD_DIR}"; exit 130; }
  [[ ${rc} == 0 ]] || die "${ds} full VJS 실패 rc=${rc} (같은 명령으로 이어서)" "${rc}"
  stage "svcheck_${ds}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order svcheck --list "${LIST}" --scores_dir "${RD}/vjs" \
      || die "${ds}: score 는 있는데 sv 가 없는 영상이 있음 (measure 가 건너뜀) → record/${ds}/vjs 를 다른 이름으로 옮기고 같은 명령 (지우지 말 것)" 3
  stage "clip_${ds}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order clip --list "${LIST}" --data_root "${DR}" --scores_dir "${RD}/vjs" --out_dir "${RD}/clips" \
      --allow_short "${LS_CLIP_ALLOW_SHORT:-0}" || die "${ds} VJS 구간 자르기 실패 (구간 frame 이 모자란 영상이면 확인 뒤 LS_CLIP_ALLOW_SHORT=1 로 같은 명령)"
  stage "videophy_${ds}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RD}/clips" --captions "${RD}/captions.csv" \
      --ckpt "${VP1}" --eval_dir "${ED}/videophy" --record_dir "${RD}/videophy" --batch_size "${LS_VP_BATCH}" \
      || die "${ds} VideoPhy PC 실패 (같은 명령으로 이어서)"
  stage "table_${ds}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order table --list "${LIST}" --scores_dir "${RD}/vjs" \
      --videophy "${ED}/videophy/videophy_per_video.csv" --ks "${LS_KS}" --ndcg_k "${LS_NDCG_K}" --out_dir "${ED}" || die "${ds} 표 실패 (값이 빠졌으면 같은 명령으로 이어서)"
  OUTS+=("${ED}/sgv_order.csv")
done
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$(for o in "${OUTS[@]}"; do d="$(basename "$(dirname "${o}")")"; awk -F, -v d="${d}" 'NR>1{printf "%s %s τ_b %s; ", d, $1, ($3 == "" ? "정의 불가" : sprintf("%.3g", $3))}' "${o}"; done)"
finish "완료" null "${msg:-표 없음}" "${OUTS[@]}" "${ST}"
