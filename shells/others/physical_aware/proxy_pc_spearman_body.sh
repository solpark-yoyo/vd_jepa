#!/bin/bash
# proxy 대 VideoPhy PC Spearman 표 몸통 (GT [보조 실험] Full VJS vs PC correlation, 노션 261201). 진입 shell 이 TODO_*·PS_* 를 정하고 source.
#   DB 마다 (PS_DBS: openvid · gen; 2026-11-27 사용자: IntPhys 2 는 GPU3 leading_sgv_intphys2_pairs 결과로 따로) 영상 단위로 Full VJS · Top-k VJS · WMReward 대 VideoPhy PC 의 Spearman ρ.
#   gen (생성형 video DB, prompt 100 × seed 1): main table 의 후보 0 영상 (VideoPhy 앞 100 prompt × seed 0, Wan2.2-TI2V-5B 480×832×97 NFE 50) 을 읽기만.
#   openvid (OpenVid 100): leading sgv n100 과 같은 표본 (sgv_order pick, jepa_sample seed 0); 그 run 이 이미 잰 VJS 는 처음 한 번 복사해 이어 잼.
#   두 DB 모두 (own_db): ① 목록  ② sgv_order fp  ③ jepa_score.measure (GPU, full VJS + sv, T PS_T fps PS_FPS center)  ④ svcheck·clip (VJS 가 본 구간)
#     ⑤ videophy_eval (GPU, PC 를 같은 구간에서, batch PS_VP_BATCH; PS_VP_CHUNK 개씩 나눠 끊겨도 이어서)
#   모든 DB: ⑥ proxy_pc_spearman cands → wmreward_bon score (GPU, 공식 scorer ViT-L, VJS 구간 영상) → record/<db>/wmreward/
#            ⑦ proxy_pc_spearman table (CPU) → eval/<db>/proxy_pc_spearman.*   ⑧ merge (CPU) → results/proxy_pc_spearman_table.{csv,md}
#   폴더 (분석 실험): workdir/_analysis/physical_aware/<결과 key>/{results/ (합친 표), eval/<db>/, record/<db>/, record/stage_times_<DB 묶음>.csv, record/log/}
#   이어 하기: 같은 명령 (measure·VideoPhy·WMReward 는 끝난 영상을 건너뜀, 표는 매번 다시). record/condition.txt 가 다르면 멈춤.
TODO_LAYOUT=erc
unset TODO_RUN_DIR; export WD_TOPIC=physical_aware   # 결과는 workdir/_analysis/physical_aware/<key>/ 에만 (상속된 값으로 다른 자리에 쓰지 않게; Codex tqdm r1)
PS_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${PS_SH_DIR}/_todo.sh" || exit 1
source "${PS_SH_DIR}/_stage.sh"
# 같은 DB 를 두 실행이 함께 쓰지 않게 DB 마다 lock (GPU 두 장에 DB 를 나눠 동시에 돌릴 수 있음: GPU=2 PS_DBS="openvid intphys2" · GPU=3 PS_DBS=gen).
#   단계 process 도 lock fd 를 물려받아 끝까지 잡음. 못 잡으면 상태 파일을 건드리지 않고 exit 2.
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${RES_DIR}/record" || exit 2
  for _db in ${PS_DBS}; do
    exec {_fd}> "${RES_DIR}/record/.run_${_db}.lock" && flock -n "${_fd}" \
      || { echo "[${TODO_ID}] 다른 실행이 DB ${_db} 를 쓰는 중 (${RES_DIR}) → 그 실행이 끝난 뒤 같은 명령 (상태 파일은 안 건드림)" >&2; exit 2; }
  done
fi
need_ori
# 1. [Parser]
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"; VP1="${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics"
WM="$(baseline_dir WMReward)"; WMV="${PS_VJEPA_CKPT:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth}"
for f in "${JM}/model.safetensors" "${VP1}/config.json" "${WMV}" "${WM}/utils.py"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치·code 없음: ${f}" 3; done
for v in PS_NUM_GPUS GPU GPU0 PS_DBS PS_N PS_GEN_SEED PS_T PS_FPS PS_BATCH PS_VP_BATCH PS_VP_CHUNK PS_WM_BATCH PS_KS PS_ALPHA PS_MAX_HOURS PS_LS_SHELL PS_GEN_DIR; do
  [[ -n "${!v}" ]] || die "${v} 가 비었음 (진입 shell)" 2
done
for v in PS_N PS_BATCH PS_VP_BATCH PS_VP_CHUNK PS_WM_BATCH; do [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || die "${v} 는 양의 정수: ${!v}" 2; done
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"
ST="${RECORD_DIR}/stage_times_${PS_DBS// /_}.csv"   # 실행 (DB 묶음) 마다 따로: DB 를 나눠 병렬로 돌려도 시간 기록이 서로 덮지 않음 (Codex mgpu r1)
LS_KEY="$(awk -F'\t' -v e="$(basename "${PS_LS_SHELL}" .sh)" '$1==e{print $2; exit}' "${ROOT}/shells/others/physical_aware/_exp_keys.tsv")"
[[ -n "${LS_KEY}" ]] || die "공개 DB 실험 key 없음 (_exp_keys.tsv): ${PS_LS_SHELL}" 2
LS_DIR="$(dirname "$(wd_analysis "${LS_KEY}")")/${LS_KEY}" || die "공개 DB 결과 폴더 조립 실패" 2
echo "[${TODO_ID}] (${MODE}) dbs=${PS_DBS} | gen ${PS_GEN_DIR#"${ROOT}"/} seed ${PS_GEN_SEED} n ${PS_N} | VJS T=${PS_T} fps=${PS_FPS} | k=${PS_KS} α=${PS_ALPHA} | 공개 DB ← ${LS_DIR#"${ROOT}"/}" | tee -a "${LOG}"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
fsha() { if [[ -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# 조건 (gen 의 VJS·PC·WMReward 값과 공개 DB 를 어디서 읽는지; 공개 DB 자체의 조건은 그 실험의 record/condition.txt 가 지킴)
COND="$(printf '%s\n' "gen_dir=${PS_GEN_DIR#"${ROOT}"/} seed=${PS_GEN_SEED} n=${PS_N}" \
  "vjs=T ${PS_T} fps ${PS_FPS} center vjepa=${JM#"${ROOT}"/} ks=${PS_KS}" "pc=videophy ${VP1#"${ROOT}"/} on vjs clip batch ${PS_VP_BATCH} chunk ${PS_VP_CHUNK}" "wmreward=${WMV#"${ROOT}"/} on vjs clip" "open_db=${LS_KEY}")"
# 보류 영상 run (PS_OV_SEED ≠ 0 또는 PS_OV_EXCLUDE) 만 OpenVid 표본 조건을 더 적음 (기존 run 의 condition.txt 는 그대로)
if [[ "${PS_OV_SEED:-0}" != 0 || -n "${PS_OV_EXCLUDE:-}" ]]; then COND+=$'\n'"openvid_pick=seed ${PS_OV_SEED:-0} exclude=$(fsha "${PS_OV_EXCLUDE:-/nonexistent}")"; fi
# 공통 lock (Codex r1): 병렬 실행 (DB 를 GPU 두 장에 나눔) 사이에서 condition.txt 확인·초기화, 합친 표 무효화·다시 만들기, 상태 json 을 차례로.
common_lock() { [[ "${DRY_RUN}" == 1 ]] && return 0; exec {CFD}> "${RES_DIR}/record/.common.lock" && flock "${CFD}"; }
common_unlock() { [[ "${DRY_RUN}" == 1 || -z "${CFD:-}" ]] || { flock -u "${CFD}"; exec {CFD}>&-; CFD=""; }; }
common_lock || die "공통 lock 실패" 2
cond_guard "${RECORD_DIR}/condition.txt" "${COND}"
# 이번 실행이 끝나기 전에는 옛 합친 표를 최신 결과로 오인하지 않게 지움 (끝에서 모든 DB 를 다시 읽어 새로 만듦; 실패하면 표 없음)
#   이번에 도는 DB 의 옛 표도 시작할 때 한꺼번에 지움 → 병렬로 도는 다른 실행의 merge 에 진행 중인 DB 가 들어가지 않음 (Codex tqdm r1)
if [[ "${DRY_RUN}" != 1 ]]; then
  rm -f "${RESULTS_DIR}/proxy_pc_spearman_table.csv" "${RESULTS_DIR}/proxy_pc_spearman_table.md"
  for _db in ${PS_DBS}; do rm -f "${EVAL_DIR}/${_db}"/proxy_pc_spearman.{csv,json} "${EVAL_DIR}/${_db}/proxy_pc_videos.csv"; done
fi
common_unlock
# VideoPhy 공식 inference 는 넘긴 목록을 다 돈 뒤에 저장 → caption 을 PS_VP_CHUNK 개씩 나눠 부름 (조각마다 record 에 확정, 끊겨도 끝난 조각은 건너뜀;
#   _rank_corr_stage 의 vp_chunked 와 같은 방식). 마지막에 전체 목록으로 한 번 더 불러 per_video (모두 점수가 있어 추론 없이 집계만).
vp_chunked() {   # vp_chunked <db> <clips> <captions> <eval dir> <record dir>
  local db="$1" vids="$2" caps="$3" ev="$4" rd="$5" cd="$5/chunks" c
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "${cd}"
    "${PYC[@]}" -c "import csv,os,sys
r=list(csv.DictReader(open(sys.argv[1],encoding='utf-8'))); n=int(sys.argv[3]); d=sys.argv[2]
for i in range(0, len(r), n):
    t=os.path.join(d, f'c{i // n:04d}.csv'); f=open(t+'.tmp','w',newline='',encoding='utf-8'); w=csv.DictWriter(f, fieldnames=['video','caption']); w.writeheader(); w.writerows(r[i:i+n]); f.close(); os.replace(t+'.tmp', t)" \
      "${caps}" "${cd}" "${PS_VP_CHUNK}" || return 1
  fi
  local nc i=0; nc=$(compgen -G "${cd}/c*.csv" | wc -l)
  for c in "${cd}"/c*.csv; do
    [[ -f "${c}" ]] || continue
    i=$((i + 1)); echo "[${TODO_ID}] ${db} VideoPhy 조각 ${i}/${nc} (${PS_VP_CHUNK} 개씩; 끝난 영상은 건너뜀)" | tee -a "${LOG}"   # 진행 표시 (사용자 규칙 2026-11-27)
    gpu_stage "videophy_${db}_$(basename "${c}" .csv)" "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${vids}" --captions "${c}" \
        --ckpt "${VP1}" --eval_dir "${cd}/eval" --record_dir "${rd}" --batch_size "${PS_VP_BATCH}" || return 1
  done
  stage "videophy_${db}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${vids}" --captions "${caps}" \
      --ckpt "${VP1}" --eval_dir "${ev}" --record_dir "${rd}" --batch_size "${PS_VP_BATCH}"
}
# 여러 GPU (PS_NUM_GPUS=N, 사용자 규칙 2026-11-27): GPU 단계를 shells/offline/common/multi_gpu.sh run_sharded 로 GPU 목록 앞 N 개에 하나씩
#   (CUDA_VISIBLE_DEVICES=<그 GPU> SHARD_ID=i NUM_SHARDS=N → measure·videophy_eval 은 env 로 영상 i % N 만, shard 마다 자기 GPU lock),
#   그다음 같은 명령을 SHARD_ID=0 NUM_SHARDS=1 로 한 번 더 (shard 조각을 들여와 빠진 것만 재고 집계 = N=1 과 같은 결과 파일). N=1 이면 지금과 같은 stage 하나.
#   shard log = record/log/shards/<단계>/shard_<i>.log, 진행은 각 shard 의 tqdm + 끝에 shard 마다 done/total 한 줄.
source "${ROOT}/shells/offline/common/multi_gpu.sh" || die "multi_gpu.sh 없음" 3
shard_stage() {   # shard_stage <이름> <명령…>: N 개 GPU 에 shard 하나씩 (run_sharded; shard 마다 자기 GPU lock)
  local name="$1"; shift
  stage "${name}_shards" 0 /usr/bin/env GPUS="${GPU}" GPU_LOCK_FMT="${GPU_LOCK_FMT}" SHARD_LOG_DIR="${RECORD_DIR}/log/shards/${name}" DRY_RUN="${DRY_RUN}" \
      /bin/bash -c 'source "$0"; run_sharded "$@"' "${ROOT}/shells/offline/common/multi_gpu.sh" "$@"
}
gpu_stage() {   # gpu_stage <이름> <명령…>: measure·videophy_eval 용 (N=1 실행이 shard 조각을 들여와 집계)
  local name="$1"; shift
  if (( PS_NUM_GPUS == 1 )); then stage "${name}" 1 "$@"; return; fi
  shard_stage "${name}" "$@" || return $?
  stage "${name}" 1 /usr/bin/env SHARD_ID=0 NUM_SHARDS=1 "$@"
}
# 2. [Run]
# gen·openvid 는 같은 단계를 이 실험 폴더에서: 목록 → 영상 지문 → caption → full VJS + sv (measure) → sv 확인 → VJS 구간 clip → VideoPhy PC (batch PS_VP_BATCH)
#   (2026-11-27 사용자: GPU2 run 은 OpenVid 100 · 생성형 100 만. IntPhys 2 는 GPU3 leading_sgv_intphys2_pairs 결과로 따로 채움 → 이 run 에서 빼서 leading sgv n100 을 더 부르지 않음)
own_db() {   # own_db <db> <data_root> <list>
  local db="$1" dr="$2" list="$3" rc
  stage "fp_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order fp --list "${list}" --data_root "${dr}" --out "${RD}/video_sha.json" \
    || die "${db}: 영상이 처음 잰 것과 다름 → 섞지 않고 멈춤 (record/${db} 를 다른 이름으로 옮기고 같은 명령; 지우지 말 것)" 2
  stage "captions_${db}" 0 "${PYC[@]}" -c 'import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1],encoding="utf-8")));t=sys.argv[2]+".tmp";f=open(t,"w",newline="",encoding="utf-8");w=csv.writer(f);w.writerow(["video","caption"]);[w.writerow([os.path.basename(x["video"]),x["caption"]]) for x in r];f.close();os.replace(t,sys.argv[2])' \
    "${list}" "${RD}/captions.csv" || die "${db} caption 표 실패"
  TO=(timeout --foreground "$(awk -v h="${PS_MAX_HOURS}" 'BEGIN{printf "%d", h*3600}')")
  gpu_stage "vjs_${db}" "${TO[@]}" "${PYE[@]}" -m utils_local.jepa_score.measure --data_root "${dr}" --list "${list}" \
      --model_key "${JM}" --out "${SCD}" --T "${PS_T}" --fps "${PS_FPS}" --window center --batch_size "${PS_BATCH}" --save_sv 1 --yield_gpu "${YIELD_GPU:-0}" --device "${DEVICE:-cuda}"
  rc=$?
  [[ ${rc} == 124 ]] && { finish "중단" null "${db} full VJS 시간 상한 PS_MAX_HOURS=${PS_MAX_HOURS} h (같은 명령으로 이어서)"; exit 124; }
  [[ ${rc} == 0 ]] || die "${db} full VJS 실패 rc=${rc} (같은 명령으로 이어서)" "${rc}"
  stage "svcheck_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order svcheck --list "${list}" --scores_dir "${SCD}" \
    || die "${db}: score 는 있는데 sv 가 없는 영상 → record/${db}/vjs 를 다른 이름으로 옮기고 같은 명령 (지우지 말 것)" 3
  stage "clip_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order clip --list "${list}" --data_root "${dr}" --scores_dir "${SCD}" --out_dir "${CLIPS}" \
    || die "${db} VJS 구간 자르기 실패 (같은 명령으로 이어서)"
  vp_chunked "${db}" "${CLIPS}" "${RD}/captions.csv" "${ED}/videophy" "${RD}/videophy" || die "${db} VideoPhy PC 실패 (같은 명령으로 이어서)"
}
for db in ${PS_DBS}; do
  RD="${RECORD_DIR}/${db}"; ED="${EVAL_DIR}/${db}"; LIST="${RD}/list.csv"; SCD="${RD}/vjs"; CLIPS="${RD}/clips"; PCV="${ED}/videophy/videophy_per_video.csv"
  [[ "${DRY_RUN}" == 1 ]] || mkdir -p "${RD}" "${ED}"
  case "${db}" in
    gen)
      DR="${PS_GEN_DIR}"
      [[ -f "${DR}/list.csv" || "${DRY_RUN}" == 1 ]] || die "생성형 DB 영상 없음: ${DR}/list.csv (main table 의 후보 0 생성이 먼저)" 3
      # 생성 기록 지문은 gen 을 처음 돌릴 때 따로 (공개 DB 만 먼저 돌려도 gen 조건이 'none' 으로 굳지 않게; Codex mgpu r1)
      cond_guard "${RD}/gen_condition.txt" "gen_list=$(fsha "${DR}/list.csv") gen_conf=$(fsha "${DR}/gen_conf.json")"
      if [[ ! -f "${LIST}" ]]; then
        stage genlist 0 "${PYC[@]}" -m utils_local.physical_aware.proxy_pc_spearman genlist --gen_list "${DR}/list.csv" --seed "${PS_GEN_SEED}" --n "${PS_N}" --out "${LIST}" \
          || die "생성형 DB 목록 실패"
      fi
      ;;
    openvid)
      # OpenVid 100 = leading sgv n100 과 같은 표본 (jepa_sample 길이 ≥ T/fps 초 중 seed 0 무작위 n). 같은 pick 을 다시 불러 같은 목록을 만들고,
      #   leading sgv 목록이 있으면 글자 단위로 같아야 함. 그 run 이 이미 잰 VJS (scores·sv) 는 처음 한 번만 이 폴더로 복사 (원본은 그대로) → 남은 영상만 잼.
      DR="${ORI_DIR}/datasets/openvid"; LRD="${LS_DIR}/record/openvid"
      if [[ ! -f "${LIST}" ]]; then
        # PS_OV_SEED (기본 0) · PS_OV_EXCLUDE (기본 없음; 2026-11-29 V-JEPA proxy 보류 영상: dev 목록을 빼고 다른 seed 로 뽑음)
        stage pick_openvid 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order pick --dataset openvid --data_root "${DR}" --n "${PS_N}" --seed "${PS_OV_SEED:-0}" --out "${LIST}" \
            --openvid_pool jepa_sample --min_seconds "$(awk -v t="${PS_T}" -v f="${PS_FPS}" 'BEGIN{printf "%g", t/f}')" ${PS_OV_EXCLUDE:+--exclude "${PS_OV_EXCLUDE}"} || die "openvid 목록 실패"
      fi
      # leading sgv n100 (seed 0 표본) 과의 대조·VJS 복사는 같은 표본일 때만 (보류 영상 run 은 다른 표본)
      if [[ "${DRY_RUN}" != 1 && -f "${LRD}/list.csv" && "${PS_OV_SEED:-0}" == 0 && -z "${PS_OV_EXCLUDE:-}" ]]; then
        cmp -s "${LIST}" "${LRD}/list.csv" || die "openvid: 이 실험 목록과 leading sgv 목록이 다름 → 섞지 않음 (${LIST} · ${LRD}/list.csv)" 2
        if [[ ! -e "${SCD}" && -s "${LRD}/vjs/scores.jsonl" && -f "${LRD}/video_sha.json" ]]; then
          # 처음 한 번만 (SCD 가 아직 없을 때): 그 run 의 lock 을 잡고 tmp 로 복사한 뒤 이름만 바꿈 (실패하면 SCD 를 만들지 않음 → 처음부터 잼; 기존 결과는 건드리지 않음).
          #   그 run 의 영상 지문 (video_sha.json) 도 같이 가져와 바로 뒤 fp 단계가 지금 영상과 대조 (영상이 바뀌었으면 섞지 않고 멈춤; Codex ovgen r1)
          tmpd="${RD}/.vjs_copy.$$"; rm -rf "${tmpd}"
          if ( exec 9> "${LS_DIR}/record/.run.lock" && flock -n 9 && cp -a "${LRD}/vjs" "${tmpd}" && cp "${LRD}/video_sha.json" "${tmpd}.sha" ) \
             && [[ ! -e "${RD}/video_sha.json" ]] && mv "${tmpd}.sha" "${RD}/video_sha.json" && mv "${tmpd}" "${SCD}"; then
            echo "[${TODO_ID}] openvid: leading sgv 가 잰 VJS $(wc -l < "${SCD}/scores.jsonl") 줄과 영상 지문을 복사 → 남은 영상만 잼" | tee -a "${LOG}"
          else
            rm -rf "${tmpd}" "${tmpd}.sha"; echo "[${TODO_ID}] openvid: leading sgv 결과를 복사하지 못함 (쓰이는 중이거나 이미 지문이 있음) → 복사 없이 잼" | tee -a "${LOG}"
          fi
        fi
      fi
      ;;
    intphys2)
      # IntPhys 2 (2026-11-27 사용자: GPU2 에서 따로 재지 않고 GPU3 leading_sgv_intphys2_pairs 결과를 씀): 장면 PS_N 개 × Possible·Impossible 짝 = 영상 2·PS_N.
      #   그 run 의 목록·VJS·sv·clip 을 읽기만, PC·WMReward 는 그 clip 에서 이 실험이 잼 (VideoPhy batch PS_VP_BATCH 로 다른 DB 와 같게).
      #   짝은 독립이 아니므로 표의 p 는 장면 단위 순열 (table --cluster_scene 1). 그 run 이 clip 까지 끝난 뒤 PS_DBS=intphys2 로 돌림.
      IPD="$(dirname "$(wd_analysis leading_sgv_intphys2_pairs)")/leading_sgv_intphys2_pairs"; IRD="${IPD}/record/intphys2"
      LIST="${IRD}/list.csv"; SCD="${IRD}/vjs"; CLIPS="${IRD}/clips"
      for f in "${LIST}" "${CLIPS}/clips.json" "${IPD}/record/condition.txt"; do
        [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "intphys2: GPU3 짝 결과가 아직 없음 ${f#"${ROOT}"/} (leading_sgv_intphys2_pairs 가 clip 까지 끝난 뒤 같은 명령)" 3
      done
      if [[ "${DRY_RUN}" != 1 ]]; then
        lc="$(< "${IPD}/record/condition.txt")"
        for want in "T=${PS_T}" "fps=${PS_FPS}" "window=center" "pc_window=vjs_clip" "seed=0" "n=${PS_N}" "vjepa=${JM#"${ROOT}"/}" "intphys2_pairs=1"; do
          [[ " ${lc} " == *" ${want} "* ]] || die "intphys2: GPU3 짝 결과 조건 (record/condition.txt) 에 ${want} 가 없음 → 섞지 않음: ${lc}" 2
        done
      fi
      # clip 이 VJS 구간과 같은 길이인지 (짧은 clip 거부) · VJS 를 잰 V-JEPA 2 가중치 지문이 지금 것과 같은지 (Codex ip2 r1)
      stage check_intphys2 0 "${PYC[@]}" -c 'import json,sys
from utils_local.jepa_score.measure import model_fingerprint
man=json.load(open(sys.argv[1])); bad=[v for v,m in man.items() if m.get("short") or (m.get("n_frames") is not None and m["n_frames"]!=m["hi"]-m["lo"]+1)]
src=json.load(open(sys.argv[2])); fp=model_fingerprint(sys.argv[3])
if bad: sys.exit(f"짧은 clip {len(bad)} 개: {bad[:2]}")
if src.get("model_fingerprint")!=fp: sys.exit("V-JEPA 2 가중치 지문이 VJS 를 잴 때와 다름")' \
        "${CLIPS}/clips.json" "${SCD}/source.json" "${JM}" || die "intphys2: GPU3 짝 결과의 clip·VJS 가중치가 이 실험과 맞지 않음 → 섞지 않음" 2
      stage captions_intphys2 0 "${PYC[@]}" -c 'import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1],encoding="utf-8")));t=sys.argv[2]+".tmp";f=open(t,"w",newline="",encoding="utf-8");w=csv.writer(f);w.writerow(["video","caption"]);[w.writerow([os.path.basename(x["video"]),x["caption"]]) for x in r];f.close();os.replace(t,sys.argv[2])' \
        "${LIST}" "${RD}/captions.csv" || die "intphys2 caption 표 실패"
      stage svcheck_intphys2 0 "${PYC[@]}" -m utils_local.physical_aware.sgv_order svcheck --list "${LIST}" --scores_dir "${SCD}" || die "intphys2: sv 가 빠진 영상" 3
      vp_chunked intphys2 "${CLIPS}" "${RD}/captions.csv" "${ED}/videophy" "${RD}/videophy" || die "intphys2 VideoPhy PC 실패 (같은 명령으로 이어서)"
      ;;
    *) die "PS_DBS 는 openvid · gen · intphys2: ${db}" 2;;
  esac
  [[ "${db}" == intphys2 ]] || own_db "${db}" "${DR}" "${LIST}"
  WMD="${RD}/wmreward"
  stage "wm_cands_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.proxy_pc_spearman cands --list "${LIST}" --out "${WMD}/candidates.csv" || die "${db} WMReward 후보 표 실패"
  # WMReward: score 는 env SHARD_ID/NUM_SHARDS 로 후보 i % N 만 scores.s<i>of<N>.jsonl 에, 그 뒤 wmreward_bon merge 가 scores.jsonl 로 합침
  #   (scorer 자체의 --num_gpus 는 GPU lock 을 안 잡아서 쓰지 않음). N=1 은 scores.jsonl 에 바로 (다른 N 의 조각은 쓰지 않고 다시 잼 — 값은 같음).
  WMCMD=("${PYE[@]}" -m utils_local.physical_aware.wmreward_bon score --cands "${WMD}/candidates.csv" --cand_root "${CLIPS}" \
      --out "${WMD}/scores.jsonl" --batch_size "${PS_WM_BATCH}" --vjepa_ckpt "${WMV}" --wm_root "${WM}")
  if (( PS_NUM_GPUS == 1 )); then
    stage "wmreward_${db}" 1 /usr/bin/env SHARD_ID=0 NUM_SHARDS=1 "${WMCMD[@]}" || die "${db} WMReward 실패 (같은 명령으로 이어서)"
  else
    shard_stage "wmreward_${db}" "${WMCMD[@]}" || die "${db} WMReward shard 실패 (같은 명령으로 이어서)"
    stage "wmreward_${db}_merge" 0 "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon merge --cands "${WMD}/candidates.csv" --cand_root "${CLIPS}" \
        --out "${WMD}/scores.jsonl" --num_shards "${PS_NUM_GPUS}" || die "${db} WMReward merge 실패 (같은 명령으로 이어서)"
  fi
  stage "table_${db}" 0 "${PYC[@]}" -m utils_local.physical_aware.proxy_pc_spearman table --name "${db}" --list "${LIST}" --scores_dir "${SCD}" \
      --videophy "${PCV}" --wmreward "${WMD}/scores.jsonl" --n "$([[ "${db}" == intphys2 ]] && echo $((2 * PS_N)) || echo "${PS_N}")" --cluster_scene "$([[ "${db}" == intphys2 ]] && echo 1 || echo 0)" --ks "${PS_KS}" --alpha "${PS_ALPHA}" --out_dir "${ED}" || die "${db} 표 실패 (값이 빠졌으면 같은 명령으로 이어서)"
done
# 합친 표는 이번에 돈 DB 와 상관없이 세 DB 를 모두 (다른 GPU 에서 따로 돈 DB 도; 없는 DB 는 '—') → 나중에 끝난 실행의 표에 다 들어감
MERGE=(--db "Generated=${EVAL_DIR}/gen/proxy_pc_spearman.json" --db "OpenVid (실영상)=${EVAL_DIR}/openvid/proxy_pc_spearman.json" --db "IntPhys 2=${EVAL_DIR}/intphys2/proxy_pc_spearman.json")
common_lock || die "공통 lock 실패" 2
stage merge 0 "${PYC[@]}" -m utils_local.physical_aware.proxy_pc_spearman merge "${MERGE[@]}" --alpha "${PS_ALPHA}" --ks "${PS_KS}" --out_dir "${RESULTS_DIR}" || die "합친 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
# 상태: 세 DB 표가 다 있으면 완료, 아니면 부분 (병렬로 도는 다른 DB 가 끝나면 그 실행이 완료로 다시 씀; 공통 lock 아래)
#   PS_REQ_DBS (기본 "gen openvid intphys2") = 완료에 필요한 DB (보류 영상 run 은 "gen openvid"; IntPhys 2 안 씀)
have=(); for d in gen openvid intphys2; do [[ -f "${EVAL_DIR}/${d}/proxy_pc_spearman.json" ]] && have+=("${d}"); done
v="완료"; for d in ${PS_REQ_DBS:-gen openvid intphys2}; do [[ -f "${EVAL_DIR}/${d}/proxy_pc_spearman.json" ]] || v="부분"; done
finish "${v}" null "proxy 대 PC Spearman 표: 표가 있는 DB ${have[*]:-없음} (이번 실행 ${PS_DBS}) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)" \
  "${RESULTS_DIR}/proxy_pc_spearman_table.md" "${RESULTS_DIR}/proxy_pc_spearman_table.csv" "${ST}"
common_unlock
