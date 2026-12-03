#!/bin/bash
# B11 몸통 (online·offline 공통): VJS 짝 판정 타당성 (생성 영상). vjs_pair_verdict_is_valid.sh 가 TODO_ID·TODO_TITLE·TODO_CRITERION·B11_* 값을 정하고 source.
#   Part 1: VideoPhy prompt 를 고르게 B11_N_PROMPTS 개 (b11_pairs select) × seed B11_N_SEEDS → Wan2.2-TI2V-5B 생성 (jepa_reward/gen.py)
#           → VideoPhy SA·PC (+ VideoPhy-2) → 정확 VJS (jepa_score/measure.py, center) → u_mag (b5_metrics) → 짝 분석 (b11_pairs part1)
#   Part 2: Part 1 원본 가운데 B11_VIOL_N 개 (prompt 고르게, 가장 작은 seed) 에 합성 위반 (b11_violate: reverse·freeze·teleport·vanish; CPU)
#           → 위반 영상의 VideoPhy PC·정확 VJS → 원본 대 위반 (b11_pairs part2). IntPhys 2 는 쓰지 않음.
#   판정 (b11_pairs report, 정의는 b11_pairs.DEFINITION): Part 1 VideoPhy PC 짝 방향 일치율 ≥ 0.6·이항 p < 0.05·top-vs-bottom ≥ 0.6 → 예.
#   폴더 (workdir 규칙 2026-11-19, 분석 실험 = wd_analysis B11): workdir/_analysis/physical_aware/B11/{results/<arm>/v<prompt 글 sha256 앞 12>_s<seed>.mp4
#     (arm = orig | 위반 type; 최종 영상은 results 에만: gen --videos_dir, 위반 영상은 원본과 같은 이름),
#     eval/{B11.json, B11_table.{csv,json}, B11.png, B11_part{1,2}.json, B11_pairs.csv, B11_videos.csv, B11_violations.csv, <arm>/{videophy*.json,
#     videophy*_per_video.csv, metrics.jsonl}}, record/{cond.txt, prompts.csv, orig/gen/ (list.csv·latents·emb·gen_conf; 영상 없음, list.csv 의 video 열 =
#     gen 기준 상대 경로 → results/orig), <arm>/{vjs/, videophy/, captions.csv, list.csv}, viol_{conf.json,src.csv,log.csv}, stage_times.csv, log/B11.log}}
#   영상을 읽는 단계 (VideoPhy·VJS·u_mag·위반) 는 모두 list.csv·captions.csv 로 (폴더를 훑지 않음).
#   이어 하기: 단계마다 python 이 끝난 video 를 건너뜀 → 같은 명령. 설정이 record/cond.txt 와 다르면 멈춤 (exit 2).
#   stage_times.csv: sec = wall (GPU lock 기다림 포함), gpu_sec = lock 을 잡은 뒤 걸린 시간 (GPU 단계만; GPU 시간 보고에 씀).
TODO_LAYOUT=erc
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"
need_ori
# 1. [Parser]
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${B11_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B11_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
EP="${B11_PROMPT_SRC:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/videophy.txt}"
for f in "${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin" "${EP}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치·입력 없음: ${f}" 3
done
[[ "${B11_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B11_VP2=0 으로 빼기)" 3
read -r -a VTYPES <<< "${B11_VIOL_TYPES//,/ }"
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
# 출력을 바꾸는 설정 전부 (batch 크기는 결과와 무관해 뺌). 같은 값이면 같은 폴더 (resume), 다르면 멈춤.
COND_KEYS="N_PROMPTS N_SEEDS SEED0 GEN_H GEN_W GEN_T NFE VP2 JT JSTRIDE VIOL_N VIOL_TYPES VIOL_FRAC VJS_SIGN N_PERM MIN_PAIRS"
COND_TXT="$(for k in ${COND_KEYS}; do v="B11_${k}"; echo "${k}=${!v}"; done
  echo "prompt_src=$(fsha "${EP}")"; echo "wan=${WAN}"; echo "vjepa=${JM}"; echo "videophy=${VP1}"; echo "videophy2=${VP2}")"
RESULTS_DIR="${RES_DIR}/results"; EVAL_DIR="${RES_DIR}/eval"; RECORD_DIR="${RES_DIR}/record"
if [[ -f "${RECORD_DIR}/cond.txt" && "$(< "${RECORD_DIR}/cond.txt")" != "${COND_TXT}" ]]; then
  die "${RECORD_DIR}/cond.txt 가 지금 설정과 다름 (섞지 않음): $(diff <(printf '%s\n' "${COND_TXT}") "${RECORD_DIR}/cond.txt" | head -5 | tr '\n' ' ')" 2
fi
G="${RECORD_DIR}/orig/gen"
echo "[B11] (${MODE}) prompt ${B11_N_PROMPTS} × seed ${B11_N_SEEDS} (seed0 ${B11_SEED0}) ${B11_GEN_H}×${B11_GEN_W}×${B11_GEN_T} nfe=${B11_NFE} \
| VJS T=${B11_JT} stride=${B11_JSTRIDE} center | VideoPhy-2 ${B11_VP2} | 위반 원본 ${B11_VIOL_N} × ${VTYPES[*]} (frac ${B11_VIOL_FRAC}) | 짝 최소 ${B11_MIN_PAIRS}" | tee -a "${LOG}"
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
ST="${RECORD_DIR}/stage_times.csv"; TS="${RECORD_DIR}/.gpu_t0"
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${RESULTS_DIR}" "${EVAL_DIR}" "${RECORD_DIR}"
  printf '%s\n' "${COND_TXT}" > "${RECORD_DIR}/cond.txt.tmp" && mv "${RECORD_DIR}/cond.txt.tmp" "${RECORD_DIR}/cond.txt"
fi
# stage <이름> <gpu 0|1> <명령…>: gpu 1 이면 GPU_LOCK 을 잡은 뒤 실행하고 lock 을 잡은 시각을 남겨 gpu_sec 를 셈. rc 75 (GPU 양보) 는 '중단'.
stage() {
  local name="$1" g="$2"; shift 2; local t0 rc gs=""; t0=$(date +%s)
  if [[ "${g}" == 1 && "${DRY_RUN}" != 1 ]]; then
    rm -f "${TS}"
    if [[ -n "${GPU_LOCK:-}" ]]; then run flock "${GPU_LOCK}" bash -c 'date +%s > "$0"; exec "$@"' "${TS}" "$@"
    else run bash -c 'date +%s > "$0"; exec "$@"' "${TS}" "$@"; fi
    rc=$?; [[ -s "${TS}" ]] && gs=$(( $(date +%s) - $(< "${TS}") ))
  else run "$@"; rc=$?; fi
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,gpu_sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${gs},${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 75 ]]; then finish "중단" null "${name}: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)"; exit 75; fi
  return ${rc}
}
caps() {  # caps <list.csv> <captions.csv>: gen list → videophy caption 목록 (video 파일 이름, caption)
  run "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));t=sys.argv[2]+'.tmp';w=csv.writer(open(t,'w',newline=''));w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];del w;os.replace(t,sys.argv[2])" "$1" "$2"
}
videophy() {  # videophy <arm> <videos dir> <captions> <bench>
  stage "$4_$1" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "$4" --videos "$2" --captions "$3" --ckpt "$([[ "$4" == videophy2 ]] && echo "${VP2}" || echo "${VP1}")" \
      --eval_dir "${EVAL_DIR}/$1" --record_dir "${RECORD_DIR}/$1/videophy" --batch_size "${B11_VP_BATCH}"
}
vjs() {  # vjs <arm> <data_root> <list>
  stage "vjs_$1" 1 "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B11_JT}" --stride "${B11_JSTRIDE}" --window center \
      --batch_size "${B11_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "$2" --list "$3" --out "${RECORD_DIR}/$1/vjs"
}
# 2. [Run]
# Part 1
stage select 0 "${PYC[@]}" -m utils_local.physical_aware.b11_pairs select --src "${EP}" --n "${B11_N_PROMPTS}" --out "${RECORD_DIR}/prompts.csv" || die "prompt 고르기 실패"
# 영상은 results/orig 에 바로 (gen --videos_dir; 이름 v<prompt 글 hash>_s<seed>, 끝난 영상은 건너뜀), list.csv·latent·log 는 record/orig/gen
stage gen_orig 1 "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${RECORD_DIR}/prompts.csv" --out "${G}" --videos_dir "${RESULTS_DIR}/orig" \
    --n_seeds "${B11_N_SEEDS}" --seed0 "${B11_SEED0}" --H "${B11_GEN_H}" --W "${B11_GEN_W}" --T "${B11_GEN_T}" --nfe "${B11_NFE}" --batch_size "${B11_GEN_BATCH}" \
    --cpu_offload "${CPU_OFFLOAD:-1}" || die "생성 실패 (같은 명령으로 이어서)"
caps "${G}/list.csv" "${RECORD_DIR}/orig/captions.csv" || die "caption 목록 실패"
videophy orig "${RESULTS_DIR}/orig" "${RECORD_DIR}/orig/captions.csv" videophy || die "VideoPhy 실패"
if [[ "${B11_VP2}" == 1 ]]; then videophy orig "${RESULTS_DIR}/orig" "${RECORD_DIR}/orig/captions.csv" videophy2 || die "VideoPhy-2 실패"; fi
vjs orig "${G}" "${G}/list.csv" || die "정확 VJS 실패 (같은 명령으로 이어서)"
stage metrics_orig 1 "${PYE[@]}" -m utils_local.physical_aware.b5_metrics --gen_dir "${G}" --out "${EVAL_DIR}/orig/metrics.jsonl" \
    --max_frames "${B11_GEN_T}" --clip_model "${B11_CLIP_MODEL}" --batch_size "${B11_MET_BATCH}" || die "u_mag 지표 실패"
VP2CSV=""; [[ "${B11_VP2}" == 1 ]] && VP2CSV="${EVAL_DIR}/orig/videophy2_per_video.csv"
stage part1 0 "${PYC[@]}" -m utils_local.physical_aware.b11_pairs part1 --list "${G}/list.csv" --vjs "${RECORD_DIR}/orig/vjs" \
    --videophy "${EVAL_DIR}/orig/videophy_per_video.csv" --videophy2 "${VP2CSV}" --metrics "${EVAL_DIR}/orig/metrics.jsonl" --out_dir "${EVAL_DIR}" \
    --vjs_sign "${B11_VJS_SIGN}" --n_perm "${B11_N_PERM}" || die "Part 1 분석 실패"
# Part 2 (보조)
if (( B11_VIOL_N != 0 )) && (( ${#VTYPES[@]} > 0 )); then
  stage violate 0 "${PYC[@]}" -m utils_local.physical_aware.b11_violate --list "${G}/list.csv" --src_root "${G}" --n_src "${B11_VIOL_N}" \
      --types "${B11_VIOL_TYPES}" --frac "${B11_VIOL_FRAC}" --results_dir "${RESULTS_DIR}" --record_dir "${RECORD_DIR}" --batch_size "${B11_VIOL_BATCH}" \
      || die "위반 영상 만들기 실패"
  for t in "${VTYPES[@]}"; do
    videophy "${t}" "${RESULTS_DIR}/${t}" "${RECORD_DIR}/${t}/captions.csv" videophy || die "${t} VideoPhy 실패"
    vjs "${t}" "${RESULTS_DIR}/${t}" "${RECORD_DIR}/${t}/list.csv" || die "${t} 정확 VJS 실패 (같은 명령으로 이어서)"
  done
  stage part2 0 "${PYC[@]}" -m utils_local.physical_aware.b11_pairs part2 --orig_vjs "${RECORD_DIR}/orig/vjs" \
      --orig_videophy "${EVAL_DIR}/orig/videophy_per_video.csv" --types "${B11_VIOL_TYPES}" --record_dir "${RECORD_DIR}" --eval_dir "${EVAL_DIR}" \
      --out_dir "${EVAL_DIR}" || die "Part 2 분석 실패"
fi
stage report 0 "${PYC[@]}" -m utils_local.physical_aware.b11_pairs report --eval_dir "${EVAL_DIR}" --min_pairs "${B11_MIN_PAIRS}" || die "판정 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${EVAL_DIR}/B11_table.json"
GH="$(awk -F, 'NR>1 && $3!="" {s+=$3} END {printf "%.2f", s/3600}' "${ST}")"
IFS=$'\t' read -r v msg <<< "$("${PY}" - "${J}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); d = r["verdict"]; e = r["part1"]["evaluators"]
f = lambda x: "n/a" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))
def one(n):
    if n not in e: return f"{n} 없음"
    a, tb, um, k = e[n]["all"], e[n]["top_bottom"], e[n]["umag_matched"], e[n]["kendall"]
    return (f"{n}: 짝 {a['agree']}/{a['n_valid']} = {f(a['rate'])} (이항 p {f(a['binom_p'])}, 순열 p {f(a.get('perm_p_two'))}), "
            f"u_mag 맞춤 {um['agree']}/{um['n_valid']} = {f(um['rate'])}, top-bottom {tb['agree']}/{tb['n_valid']} = {f(tb['rate'])}, τ 평균 {f(k['mean'])}")
p2 = r.get("part2") or {}
v2 = "; ".join(f"{t}: VJS 원본>위반 {x['vjs']['n_orig_higher']}/{x['vjs']['n']}, PC {x['videophy_pc']['n_orig_higher']}/{x['videophy_pc']['n']}" for t, x in p2.get("types", {}).items())
print(d["verdict"], f"{d['reason']} | {one('videophy_pc')} | {one('videophy2_pc')} | Part 2 (보조) {v2 or '없음'}", sep="\t")
PY
)"
EXTRA_JSON="\"gpu_hours_stage\": ${GH}"
finish "${v}" "$(cat "${J}")" "${msg}" "${J}" "${EVAL_DIR}/B11_table.csv" "${EVAL_DIR}/B11.png" "${EVAL_DIR}/B11_pairs.csv" "${ST}"
