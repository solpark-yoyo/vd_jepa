#!/bin/bash
# B15 몸통 (online·offline 공통): VideoREPA 공식 inference 그대로 CogVideoX-5B · CogVideoX-5B + VideoREPA_5B LoRA (작가 공개) 로 VideoPhy prompt 영상 생성
#   → VideoPhy·VideoPhy-2 (B8 wrapper = VideoREPA 공식 평가) → 표 (VideoREPA 논문 표 4 열) + 같은 prompt 의 작가 공개 영상 점수와 prompt 별 나란히.
#   videorepa_official_reproduces.sh 가 TODO_ID·값 (B15_*) 을 정하고 source. 출력 자리는 아래 "폴더 조립" 한 곳 (shells/others/_paths.sh 함수) 에서만 정하고 python 에 인자로 넘김.
#   폴더 (owner 2026-11-18 workdir 규칙, shells/others/_paths.sh 머리말):
#     method (설정 폴더 없음, 학습 없음): baseline (= CogVideoX-5B, 우리가 생성) · videorepa_released (= VideoREPA-5B_released, 공개 LoRA, 우리가 생성)
#       · baseline_authors_videos · videorepa_released_authors_videos (작가 공개 영상, examples/assets/videorepa_reference; 평가만)
#     workdir/<ckpt>/<method>/{results/<setting>/*.mp4, eval/physical_aware/{videophy,videophy2}/<setting>/, record/<setting>/{gen_conf.json, timing.csv,
#       captions.csv, prompts_used.csv, <ID>_gen_cond.txt, videophy/}}
#     표 workdir/<ckpt>/_tables/physical_aware/videophy/<setting>/B15/{B15_table.*, B15_per_prompt.*, record/{cond.txt, stage_times.csv, inputs/<method>/}}
#       (inputs/ = 표 python 이 한 폴더에서 읽는 videophy*_per_video.csv 의 사본: eval 이 bench 마다 다른 폴더라서)
#     판정 workdir/<ckpt>/_runs/physical_aware/B15/eval/B15.json, log …/record/log/B15.log
#   생성 설정 = utils_local/third_party/VideoREPA/inference/generate.py (utils_local/physbench/vrepa_gen.py 머리말에 줄 번호).
#   VideoPhy-2 는 공식으로는 자기 caption (inference/videophy2.csv) 을 쓰지만 여기서는 같은 VideoPhy prompt 로 매김 → 표에서 "참고".
#   이어 하기: 생성은 mp4, 평가는 record 의 점수 csv 를 보고 끝난 video 를 건너뜀 → 같은 명령. Ctrl-C·kill = "중단".
set -o pipefail
SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"     # DETACH 재실행용 (cd 전에 절대 경로)
_B15_HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${_B15_HERE}/../../others/_common.sh"
source "${ROOT}/shells/others/_paths.sh"
cd "${ROOT}" || exit 1
TOPIC=physical_aware; PY="${B_PYTHON:-${PY}}"; DRY_RUN="${DRY_RUN:-0}"
# 1. [Parser] — 폴더 조립 (여기 한 곳)
BASE="${B15_BASE_CKPT:-${ROOT}/ckpt/original_ckpt/ours/CogVideoX-5b}"
CKPT_NAME="$(basename "${BASE}")"
LORA_DIR="${B15_LORA_DIR:-${ROOT}/ckpt/original_ckpt/baselines/videorepa/released/VideoREPA_5B}"
REF_DIR="${B15_REF_DIR:-${ROOT}/examples/assets/videorepa_reference}"
# 빈 값 = B8_ref 대조 (작가 영상 VideoPhy 점수 재현) 안 함. 기본 = 새 자리 (_analysis/B8_ref/eval), 없으면 옛 자리
_b8_new="$(wd_analysis B8_ref)/eval"; _b8_old="${ROOT}/workdir/online/physical_aware/B8_ref/eval"
[[ -d "${_b8_new}" || ! -d "${_b8_old}" ]] && _b8_def="${_b8_new}" || _b8_def="${_b8_old}"
B8_EVAL="${B15_B8_EVAL-${_b8_def}}"
FFMPEG="${B15_FFMPEG:-$(command -v ffmpeg || ls "${HOME}"/anaconda3/envs/*/bin/ffmpeg 2>/dev/null | head -1)}"   # 작가 영상과 같은 libx264 인코딩
VP1="${B15_VIDEOPHY_CKPT:-${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B15_VIDEOPHY2_CKPT:-${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
SETTING="${B15_SETTING}"; _wd_name setting "${SETTING}" || exit 2
TABLE_DIR="$(wd_table "${CKPT_NAME}" videophy "${SETTING}" "${TODO_ID}")" || exit 2
RUN_DIR="$(wd_run "${CKPT_NAME}" "${B15_RUN_ID:-${TODO_ID}}")" || exit 2   # B15_RUN_ID: method 하나만 도는 front-end (main_results/…/run_*_cogvideox.sh) 의 판정·log 자리
LOG="${RUN_DIR}/record/log/${TODO_ID}.log"; RES_JSON="${RUN_DIR}/eval/${TODO_ID}.json"; ST="${TABLE_DIR}/record/stage_times.csv"
LOOP="${ROOT}/research_log/${TOPIC}/LOOP_RESULTS.md"
GEN_ARMS=("CogVideoX-5B" "VideoREPA-5B_released")              # 표시 이름 (= 옛 폴더 이름); method 폴더는 wd_method
# front-end 용 (2026-11-18): B15_ARMS = 생성 arm 일부만 (쉼표; 기본 둘 다), B15_AUTHORS=0 = 작가 공개 영상 평가 빼기, B15_SKIP_TABLE=1 = 표·prompt 별 표 빼기
#   (비교 표는 shells/{online,offline}/exp_main/_all/make_full_table_cogvideox.sh)
if [[ -n "${B15_ARMS:-}" ]]; then
  set -f; _sel=(${B15_ARMS//,/ }); set +f; GEN_ARMS=()
  for a in "${_sel[@]}"; do
    case "${a}" in CogVideoX-5B|baseline) GEN_ARMS+=("CogVideoX-5B");; VideoREPA-5B_released|videorepa_released) GEN_ARMS+=("VideoREPA-5B_released");;
      *) echo "[${TODO_ID}] B15_ARMS 에 모르는 arm: ${a} (CogVideoX-5B|baseline, VideoREPA-5B_released|videorepa_released)" >&2; exit 2;; esac
  done
  (( ${#GEN_ARMS[@]} > 0 )) || { echo "[${TODO_ID}] B15_ARMS 가 비었음" >&2; exit 2; }
fi
B15_AUTHORS="${B15_AUTHORS:-1}"; B15_SKIP_TABLE="${B15_SKIP_TABLE:-0}"
AUTH_ARMS=(); [[ "${B15_AUTHORS}" == 1 ]] && AUTH_ARMS=("${GEN_ARMS[@]/%/_authors_videos}")
[[ "${B15_AUTHORS}" == 1 || "${B15_SKIP_TABLE}" == 1 ]] || { echo "[${TODO_ID}] B15_AUTHORS=0 은 B15_SKIP_TABLE=1 과 같이 (B15 표는 작가 영상 행을 씀)" >&2; exit 2; }
gen_lora() { [[ "$1" == "VideoREPA-5B_released" ]] && echo "${LORA_DIR}" || echo ""; }
ref_sub() { case "$1" in CogVideoX-5B) echo CogVideoX_5B;; VideoREPA-5B_released) echo VideoREPA_5B;; esac; }   # 작가 공개 폴더 / B8_ref eval 이름
declare -A MD=() A_RES=() A_EVP=() A_EVP2=() A_REC=()
for a in "${GEN_ARMS[@]}" "${AUTH_ARMS[@]}"; do
  MD[${a}]="$(wd_method_dir "${CKPT_NAME}" "${a}")" || exit 2
  wd_set_dirs "${MD[${a}]}" "${SETTING}" || exit 2
  A_RES[${a}]="${RESULTS_DIR}"; A_EVP[${a}]="${EVAL_VP_DIR}"; A_EVP2[${a}]="${EVAL_VP2_DIR}"; A_REC[${a}]="${RECORD_DIR}"
done
INPUTS="${TABLE_DIR}/record/inputs"      # 표 입력 사본 (method 폴더 이름)
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  mkdir -p "$(dirname "${LOG}")"
  DETACH=0 setsid nohup bash "${SELF}" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID} $(date -u +%FT%TZ) ${LOG}" >> "${ROOT}/workdir/run.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (log ${LOG})"; exit 0
fi
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${TABLE_DIR}/record" "${RUN_DIR}/eval" "${RUN_DIR}/record/log"
  for a in "${!MD[@]}"; do mkdir -p "${A_REC[${a}]}"; done
  for a in "${GEN_ARMS[@]}"; do mkdir -p "${A_RES[${a}]}"; done
fi
T_START=$(date +%s)
finish() {   # finish <판정> <한 줄 요약> [결과 파일 …]
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN: 결과 안 씀"; return 0; }
  local v="$1" msg="$2"; shift 2
  local h; h=$(awk -v s="$(( $(date +%s) - T_START ))" 'BEGIN{printf "%.2f", s/3600}')
  local files=""; (( $# )) && files=$(printf '"%s",' "${@#"${ROOT}"/}"); files="[${files%,}]"
  printf '{"todo": "%s", "name": "%s", "mode": "%s", "title": "%s", "setting": "%s", "verdict": "%s", "criterion": null, "summary": "%s", "wall_hours": %s, "files": %s, "time": "%s"}\n' \
    "${TODO_ID}" "${TODO_NAME}" "${MODE}" "${TODO_TITLE}" "${SETTING}" "${v}" "${msg//\"/\'}" "${h}" "${files}" "$(date -u +%FT%TZ)" > "${RES_JSON}.tmp" && mv "${RES_JSON}.tmp" "${RES_JSON}"
  { echo; echo "## [${MODE}] ${TODO_ID}: ${TODO_NAME} — ${TODO_TITLE} — $(date -u +%FT%TZ) — ${v}"
    echo "- 결론: ${msg}"; echo "- 판정 기준: ${TODO_CRITERION}"; echo "- wall-h (이번 실행, lock 대기 포함): ${h}"; echo "- 결과: \`${RES_JSON#"${ROOT}"/}\`"; } >> "${LOOP}"
  echo "[${TODO_ID}] ${v}: ${msg}"; echo "[Done] ${TODO_ID} (${MODE}) → ${RES_JSON#"${ROOT}"/} (log ${LOG#"${ROOT}"/})"
}
die() { echo "[${TODO_ID}] 오류: $1" | tee -a "${LOG}" >&2; finish "실패" "$1"; exit "${2:-1}"; }
# run: 명령을 뒤에서 돌리고 wait (bash 는 앞에서 도는 명령이 끝날 때까지 trap 을 미룸 → wait 로 기다려야 신호에 바로 반응)
run() { echo "+ $*" | tee -a "${LOG}"; [[ "${DRY_RUN}" == 1 ]] && return 0; "$@" > >(tee -a "${LOG}") 2>&1 & local pid=$!; wait "${pid}"; }
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }   # 자식 (flock·python·tee) 까지
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
gpu() { if [[ -n "${GPU_LOCK:-}" && "${DRY_RUN}" != 1 ]]; then flock "${GPU_LOCK}" "$@"; else "$@"; fi; }
stage() {   # stage <이름> <명령…>: wall 시간을 표 폴더 record/stage_times.csv 에; exit 130 (python 이 신호로 멈춤) 은 "중단"
  local name="$1"; shift; local t0 rc; t0=$(date +%s)
  run "$@"; rc=$?
  if [[ "${DRY_RUN}" != 1 ]]; then [[ -f "${ST}" ]] || echo "stage,sec,rc,finished_utc" > "${ST}"; echo "${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"; fi
  if [[ ${rc} == 130 ]]; then finish "중단" "${name}: 신호로 멈춤 (같은 명령으로 이어서)"; exit 130; fi
  return ${rc}
}
put_cond() {   # put_cond <파일> <글>: 있으면 같아야 함 (다르면 섞지 않고 멈춤), 없으면 tmp → rename 으로 씀
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then
    die "$1 이 지금 설정과 다름 (섞지 않음; 다른 B15_SETTING 을 쓰기): $(diff <(printf '%s\n' "$2") "$1" | head -5 | tr '\n' ' ')" 2
  fi
  [[ "${DRY_RUN}" == 1 ]] || { printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; } || die "$1 쓰기 실패"
}
stage_inputs() {   # stage_inputs <method>: 그 method 의 videophy·videophy2 per_video csv·json 을 표 입력 폴더 하나로 (tmp → rename; 없으면 건너뜀)
  local m="$1" d f src; d="${INPUTS}/$(wd_method "${m}")"
  mkdir -p "${d}" || return 1
  for f in videophy.json videophy_per_video.csv videophy2.json videophy2_per_video.csv; do
    src="${A_EVP[${m}]}/${f}"; [[ "${f}" == videophy2* ]] && src="${A_EVP2[${m}]}/${f}"
    if [[ -f "${src}" ]]; then cp -p "${src}" "${d}/${f}.tmp" && mv -f "${d}/${f}.tmp" "${d}/${f}" || return 1
    elif [[ -f "${d}/${f}" ]]; then mv -f "${d}/${f}" "${d}/${f}.stale" || return 1; fi   # 이번 평가에 없는 bench 의 옛 사본은 표에서 뺌 (지우지 않고 .stale)
  done
}
echo "[${TODO_ID}: ${TODO_NAME}] (${MODE}) ${TODO_TITLE} | base=${BASE} lora=${LORA_DIR} | prompts=${B15_PROMPTS} limit=${B15_LIMIT} batch=${B15_BATCH} offload=${B15_OFFLOAD} | setting=${SETTING} | 표 ${TABLE_DIR} | python=${PY}" | tee -a "${LOG}"
for a in "${GEN_ARMS[@]}" "${AUTH_ARMS[@]}"; do echo "[${TODO_ID}]   ${a} → ${MD[${a}]#"${ROOT}"/}" | tee -a "${LOG}"; done
CK_IN=(); [[ -n "${B8_EVAL}" && "${B15_AUTHORS}" == 1 ]] && for a in "${GEN_ARMS[@]}"; do CK_IN+=("${B8_EVAL}/$(ref_sub "${a}")/videophy_per_video.csv"); done
NEED_IN=()                                                     # 고른 arm 에 필요한 입력만: 공개 LoRA 는 그 arm 이 있을 때, 작가 영상은 B15_AUTHORS=1 일 때
for a in "${GEN_ARMS[@]}"; do
  [[ -n "$(gen_lora "${a}")" ]] && NEED_IN+=("$(gen_lora "${a}")/pytorch_lora_weights.safetensors")
  [[ "${B15_AUTHORS}" == 1 ]] && NEED_IN+=("${REF_DIR}/$(ref_sub "${a}")/videophy")
done
for f in "${BASE}/model_index.json" "${VP1}/config.json" "${B15_PROMPTS}" "${CK_IN[@]}" "${NEED_IN[@]}" "${FFMPEG:-ffmpeg 없음 (B15_FFMPEG)}"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "입력 없음: ${f}" 3
done
[[ "${DRY_RUN}" == 1 ]] || grep -q '"CogVideoXPipeline"' "${BASE}/model_index.json" || die "B15 는 CogVideoX 바탕만 (VideoREPA 공식 inference): ${BASE}" 2
[[ "${B15_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B15_VP2=0 으로 빼기)" 3
PSHA="$(sha256sum "${B15_PROMPTS}" 2>/dev/null | cut -c1-16)"
# 평가 설정 (setting 폴더의 모든 행이 같아야 함) → 표 폴더 record/cond.txt (옛 setting 폴더 record/cond.txt 와 같은 글; B16 이 이것을 맞춰 봄)
COND_TXT="$(printf '%s\n' "base=${BASE}" "lora=${LORA_DIR}" "prompts=${PSHA}" "vp2=${B15_VP2}" \
  "videophy=${VP1}" "videophy2=${VP2}" "ref=${REF_DIR}" "encoder=ffmpeg libx264 crf23" ${B15_H:+"H=${B15_H}"} ${B15_W:+"W=${B15_W}"} ${B15_T:+"T=${B15_T}"} ${B15_STEPS:+"steps=${B15_STEPS}"})"
put_cond "${TABLE_DIR}/record/cond.txt" "${COND_TXT}"
# method 마다 생성·평가 조건 → record/<setting>/<ID>_gen_cond.txt (ID 마다; 같은 method 폴더의 같은 setting 에 다른 조건이 섞이지 않게)
for a in "${GEN_ARMS[@]}"; do
  put_cond "${A_REC[${a}]}/${TODO_ID}_gen_cond.txt" "$(printf '%s\n' "base=${BASE}" "lora=$(gen_lora "${a}")" "prompts=${PSHA}" "limit=${B15_LIMIT}" \
    "gen=vrepa_gen ${B15_H:-480}x${B15_W:-720}x${B15_T:-49} steps ${B15_STEPS:-50} encoder ffmpeg libx264 crf23" "videophy=${VP1}" "videophy2=${VP2} vp2=${B15_VP2}")"
  [[ "${B15_AUTHORS}" == 1 ]] || continue
  ra="${a}_authors_videos"
  put_cond "${A_REC[${ra}]}/${TODO_ID}_gen_cond.txt" "$(printf '%s\n' "videos=${REF_DIR}/$(ref_sub "${a}")/videophy" "prompts=${PSHA}" "limit=${B15_LIMIT}" \
    "videophy=${VP1}" "videophy2=${VP2} vp2=${B15_VP2}")"
done
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
P=(--prompts "${B15_PROMPTS}" --limit "${B15_LIMIT}")
# 해상도·frame·step (사용자 2026-11-17: online 만 줄임). 비우면 vrepa_gen 기본 = 공식 480×720×49, 50 step. 값을 주면 cond 에 들어가 공식 결과와 섞이지 않음.
RES=(); [[ -n "${B15_H:-}" ]] && RES+=(--height "${B15_H}"); [[ -n "${B15_W:-}" ]] && RES+=(--width "${B15_W}")
[[ -n "${B15_T:-}" ]] && RES+=(--num_frames "${B15_T}"); [[ -n "${B15_STEPS:-}" ]] && RES+=(--steps "${B15_STEPS}")
vp() {   # vp <arm> <videos 폴더> <captions csv>: VideoPhy (+ VideoPhy-2). B15_VP_CHUNK=k (>0) 면 앞 k, 2k, … video 씩 나눠 불러
  #   (videophy_eval 은 SA·PC 단계가 끝나야 점수를 적음 → 덩어리마다 기록, 끊겨도 끝난 덩어리는 건너뜀; 덩어리마다 평가기를 다시 읽음)
  #   eval 은 bench 마다 다른 폴더 (eval/physical_aware/<bench>/<setting>), record 는 같은 record/<setting>/videophy (파일 이름이 bench 마다 다름)
  local n=0 lims=() k b ck ed
  [[ "${DRY_RUN}" == 1 ]] || n=$(( $(wc -l < "$3") - 1 ))
  if (( B15_VP_CHUNK > 0 && n > B15_VP_CHUNK )); then for ((k = B15_VP_CHUNK; k < n; k += B15_VP_CHUNK)); do lims+=("${k}"); done; fi
  lims+=(0)
  for b in videophy videophy2; do
    [[ "${b}" == videophy2 && "${B15_VP2}" != 1 ]] && continue
    ck="${VP1}"; ed="${A_EVP[$1]}"; [[ "${b}" == videophy2 ]] && { ck="${VP2}"; ed="${A_EVP2[$1]}"; }
    for k in "${lims[@]}"; do
      stage "${b}_$1_l${k}" gpu "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "${b}" --videos "$2" --captions "$3" --ckpt "${ck}" \
          --eval_dir "${ed}" --record_dir "${A_REC[$1]}/videophy" --batch_size "${B15_VP_BATCH}" --limit "${k}" || die "$1 ${b} 실패"
    done
  done
}
# 2. [Run]
# ① 생성 (arm 마다; 끝난 mp4 건너뜀)
for arm in "${GEN_ARMS[@]}"; do
  stage "gen_${arm}" gpu "${PYE[@]}" -m utils_local.physbench.vrepa_gen gen --model_path "${BASE}" --lora_path "$(gen_lora "${arm}")" "${P[@]}" "${RES[@]}" \
      --out_videos "${A_RES[${arm}]}" --record_dir "${A_REC[${arm}]}" --batch_size "${B15_BATCH}" --offload "${B15_OFFLOAD}" --encoder ffmpeg --ffmpeg "${FFMPEG}" \
      || die "${arm} 생성 실패 (같은 명령으로 이어서)"
done
# ② 평가: 우리가 생성한 영상
for arm in "${GEN_ARMS[@]}"; do vp "${arm}" "${A_RES[${arm}]}" "${A_REC[${arm}]}/captions.csv"; done
# ③ 평가: 같은 prompt 의 작가 공개 영상 (공식 파일 이름 = generate_csv.py)
[[ "${B15_AUTHORS}" == 1 ]] && for arm in "${GEN_ARMS[@]}"; do
  ra="${arm}_authors_videos"
  run "${PYC[@]}" -m utils_local.physbench.vrepa_gen captions "${P[@]}" --suffix "" --out "${A_REC[${ra}]}/captions.csv" || die "${ra} caption 목록 실패"
  vp "${ra}" "${REF_DIR}/$(ref_sub "${arm}")/videophy" "${A_REC[${ra}]}/captions.csv"
done
# ④ 표 (VideoREPA 논문 표 4 열; utils_local/physbench/vrepa_table.py) + prompt 별 나란히 (+ 작가 영상 VideoPhy 점수가 B8_ref 와 같은지)
if [[ "${B15_SKIP_TABLE}" == 1 ]]; then   # front-end: method 하나 생성·평가까지 (표는 make_full_table_cogvideox.sh)
  [[ "${DRY_RUN}" == 1 ]] && { finish x x; exit 0; }
  finish "완료 (표 없음)" "$(IFS=,; echo "${GEN_ARMS[*]}") 생성·평가 끝 (setting ${SETTING}); 비교 표 = make_full_table_cogvideox.sh" "${ST}"; exit 0
fi
#    표 python 은 videophy·videophy2 per_video csv 를 한 폴더에서 읽음 → 표 폴더 record/inputs/<method>/ 로 사본 (eval 원본은 그대로)
TA=(); CK=()
for arm in "${GEN_ARMS[@]}"; do
  ra="${arm}_authors_videos"
  run stage_inputs "${arm}" || die "${arm} 표 입력 사본 실패"; run stage_inputs "${ra}" || die "${ra} 표 입력 사본 실패"
  TA+=(--arm "${arm} (ours-generated)=${INPUTS}/$(wd_method "${arm}")" --arm "${arm} (authors' videos)=${INPUTS}/$(wd_method "${ra}")")
  [[ -n "${B8_EVAL}" ]] && CK+=(--check "${INPUTS}/$(wd_method "${ra}")=${B8_EVAL}/$(ref_sub "${arm}")/videophy_per_video.csv")
done
stage table "${PYC[@]}" -m utils_local.physbench.vrepa_table "${TA[@]}" --out "${TABLE_DIR}/${TODO_ID}_table" || die "표 실패"
stage per_prompt "${PYC[@]}" -m utils_local.physbench.perprompt "${TA[@]}" "${CK[@]}" --out "${TABLE_DIR}/${TODO_ID}_per_prompt" || die "prompt 별 표 실패"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x x; exit 0; }
msg="$("${PYC[@]}" - "${TABLE_DIR}/${TODO_ID}_table.csv" <<'PY'
import csv, sys
print("; ".join(" ".join(f"{k} {v}" for k, v in r.items()) for r in csv.DictReader(open(sys.argv[1]))))
PY
)"
OUTS=("${TABLE_DIR}/${TODO_ID}_table.csv" "${TABLE_DIR}/${TODO_ID}_table.md" "${TABLE_DIR}/${TODO_ID}_per_prompt.csv")
(( ${#CK[@]} > 0 )) && OUTS+=("${TABLE_DIR}/${TODO_ID}_per_prompt_check.json")   # 작가 점수와 대조했을 때만 생김
finish "표 작성" "${msg} (VideoPhy-2 는 VideoPhy prompt 로 매긴 참고 값)" "${OUTS[@]}" "${ST}"
