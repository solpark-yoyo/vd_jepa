#!/bin/bash
# 학습된 LoRA 를 reference 논문 평가 묶음으로 (B19)
# B19 (online): 이미 학습된 Wan2.2-5B LoRA 를 reference 논문 평가 묶음 (VideoPhy-2 · PhyGenBench 오픈 경로) 으로 비교 — 학습 없음
# =====================================================================================================
# Exp: B19 online. arm (λ 0.1 · lr 1e-4 판, 목록·확인은 utils_local/physbench/b19_table.py): baseline (LoRA 없음) · base · VideoREPA · PGML · PGML-trans ·
#      ours (aprx_vjs · vjs_rw · vjs_rw_temporal · lpmc_trans · vjs_infonce · vjs_infonce_temporal). B18 강화판 (λ 0.5, neg 0.25) 은 두 LoRA 가 모두 끝나 있으면 별도 행으로 더함.
#      생성: utils_local.jepa_reward.gen, 해상도·frame·step·seed = B19_H·B19_W·B19_T·B19_NFE·B19_EVAL_SEED (기본 256×448×17, NFE 20, seed 42), prompt 당 1 영상, 짧은 원문 prompt
#            (examples/assets/physical_aware/{videophy2,phygenbench}/online10.csv 의 caption 열).
#      평가: utils_local.physbench.physical_aware_eval — VideoPhy-2 prompt 10 개는 videophy2 (SA≥4, PC≥4, 둘 다≥4), PhyGenBench prompt 10 개는 phygenbench (오픈 경로, GPT-4o 없음, llava_desc official).
# 목적: 주 바탕 모델 Wan2.2-TI2V-5B 의 기존 LoRA 들을 reference 논문 평가로 나란히 비교 (소규모 online)
# 판정 기준: 표만 (prompt 10 개라 참고). 1 순위 지표 = VideoPhy-2 both≥4, 동률은 PhyGenBench Avg. baseline 묶음·ours 묶음 각각의 최고 행에 위첨자 *.
# 선행: B9 · B14 · B18 의 LoRA (ckpt/lora_ckpt), ckpt/original_ckpt/evaluator/phyeval/{videophy_2_auto, phygenbench/hf_hub}, conda env vd · phygen · phygen_iv2
# Run:     B19_ALLOW_GEN=1 bash shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh       Detach: DETACH=1 …       Dry-run: DRY_RUN=1 …   (끊기면 같은 명령으로 이어서)
#          B19_ALLOW_GEN=1 이 없으면 시작하지 않음: 생성 설정 (H·W·T·NFE) 이 확정된 뒤에만 켠다 (바탕 모델이 기본 설정에서 깨진 영상을 내는지 확인 중, 2026-11-18).
# 결과:    workdir/_analysis/physical_aware/B19/ (분석 실험 = wd_analysis B19, shells/others/_paths.sh; 2026-11-19 workdir 규칙)
#            eval/B19.json (판정) · eval/B19_table.{md,csv,json} · eval/<arm>/ (arm 별 집계 복사)
#            record/{generation.txt (= SETTING gen<H>x<W>x<T>_nfe<NFE>_seed<S>; 다르면 섞지 않고 멈춤), run_id.txt, prompts.csv, prompts_<bench>.csv,
#                    captions_<bench>.csv, arms.tsv, valid_stages.tsv, B19_stage_times.csv, log/B19.log}
#            arms/<arm>/ = arm 마다 method 폴더 꼴 (wd_results·wd_record·wd_eval; bench 마다 setting vp2_10_seed<S>_<HxWxT> · pgb10_seed<S>_<HxWxT>):
#              results/{videophy2,phygenbench}/v<prompt 글 sha256 앞 12>_s<S>.mp4 (최종 영상은 여기에만: gen --videos_dir)
#              record/<prompt_name>/{generation.txt, 10/{gen/ (list.csv·latent; 영상 없음), <bench>/ (평가기 점수 원본·지문)}}, record/stages/ (단계 완료 표시)
#              eval/physical_aware/<bench>/10/ (평가기 출력)
#          영상을 읽는 단계 (평가·지문) 는 captions_<bench>.csv 의 이름으로 (폴더를 훑지 않음). 옛 결과 workdir/online/physical_aware/B19/ 는 그대로 둠.
# Env:     4090 공용, conda env vd. GPU 단계마다 flock ${GPU_LOCK} (기본 ~/tmp/gpu4090.lock) 안에서 gpu_yield 뒤 실행 (남의 GPU process 우선, 건드리지 않음).
#          batch: B19_GEN_BATCH (생성) · B19_VP_BATCH (VideoPhy-2) · B19_PGB_BATCH (PhyGenBench). B19_ARMS=a,b 면 그 arm 만.
# =====================================================================================================
set -o pipefail
SELF="$(cd "$(dirname "$0")" && pwd -P)/$(basename "$0")"
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_common.sh"
cd "${ROOT}" || exit 1
source "${ROOT}/shells/others/_paths.sh" || exit 2
source "$(dirname "${BASH_SOURCE[0]}")/../../../../../others/_exp.sh" || exit 2; DRY_RUN="${DRY_RUN:-0}"
export PYTHONNOUSERSITE=1
[[ -w "${TMPDIR:-/tmp}" ]] || export TMPDIR="${HOME}/tmp"
[[ "${DRY_RUN}" == 1 ]] || mkdir -p "${TMPDIR}" 2> /dev/null
PY="${B_PYTHON:-${HOME}/anaconda3/envs/vd/bin/python}"; [[ -x "${PY}" ]] || PY="$(pick_python)"
# 1. [Parser] — 값 (환경변수로 덮어씀) 과 폴더 조립 (여기 한 곳)
H="${B19_H:-256}"; W="${B19_W:-448}"; T="${B19_T:-17}"; NFE="${B19_NFE:-20}"; EVAL_SEED="${B19_EVAL_SEED:-42}"; RANK="${B19_RANK:-16}"
GEN_BATCH="${B19_GEN_BATCH:-2}"; VP_BATCH="${B19_VP_BATCH:-4}"; PGB_BATCH="${B19_PGB_BATCH:-10}"
ONLY_ARMS="${B19_ARMS:-}"
GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"
CKO="${ROOT}/ckpt/original_ckpt"; WAN="${B19_WAN:-${CKO}/ours/Wan2.2-TI2V-5B-Diffusers}"; LORA_ROOT="${ROOT}/ckpt/lora_ckpt"
VP2_CSV="${ROOT}/examples/assets/physical_aware/videophy2/online10.csv"; PGB_CSV="${ROOT}/examples/assets/physical_aware/phygenbench/online10.csv"
SETTING="gen${H}x${W}x${T}_nfe${NFE}_seed${EVAL_SEED}"
OUT="$(wd_analysis "${TODO_ID}")" || exit 2
EVAL_DIR="${OUT}/eval"; RECORD_DIR="${OUT}/record"; ARM_ROOT="${OUT}/arms"; GEN_F="${RECORD_DIR}/generation.txt"
declare -A SET=(); SET[videophy2]="$(wd_setting vp2_10 "${EVAL_SEED}" 1 "${H}x${W}x${T}")" && SET[phygenbench]="$(wd_setting pgb10 "${EVAL_SEED}" 1 "${H}x${W}x${T}")" || exit 2
LOG="${RECORD_DIR}/log/${TODO_ID}.log"; RES_JSON="${EVAL_DIR}/${TODO_ID}.json"; ST="${RECORD_DIR}/${TODO_ID}_stage_times.csv"; ARMS_TSV="${RECORD_DIR}/arms.tsv"; VALID_TSV="${RECORD_DIR}/valid_stages.tsv"
inside_workdir() {   # 쓰기 전에 실제 경로 (symlink 를 따라감) 가 ROOT/workdir 안인지, 임시 파일 <경로>.tmp 도 같이 확인 (symlink 인 임시 파일은 거부). 아니면 아무것도 쓰지 않고 멈춤
  local d p wd; wd="$(realpath -m "${ROOT}/workdir")"
  for d in "$@"; do
    for p in "${d}" "${d}.tmp"; do [[ "$(realpath -m "${p}")/" == "${wd}/"* ]] || { echo "[${TODO_ID}] 오류: 출력 자리가 workdir 밖을 가리킴: ${p}" >&2; exit 2; }; done
    [[ ! -L "${d}.tmp" ]] || { echo "[${TODO_ID}] 오류: 임시 파일 자리가 symlink 임: ${d}.tmp" >&2; exit 2; }
  done
}
no_links() {   # 출력 폴더 아래에 symlink 가 있으면 멈춤 (이 실험의 출력은 symlink 를 만들지 않음; 생성기·평가기가 쓰는 개별 파일·임시 파일까지 막음)
  local l; [[ -e "$1" || -L "$1" ]] || return 0
  l="$(find "$1" -type l -print -quit)"; [[ -z "${l}" ]] || { echo "[${TODO_ID}] 오류: 출력 폴더 안에 symlink 가 있음: ${l}" >&2; exit 2; }
}
no_links "${OUT}"
inside_workdir "${OUT}" "${ARM_ROOT}" "${EVAL_DIR}" "${RECORD_DIR}" "${LOG}" "${RES_JSON}" "${ST}" "${ARMS_TSV}" "${VALID_TSV}" "${RECORD_DIR}/run_id.txt" "${GEN_F}" "${RECORD_DIR}/log/${TODO_ID}.run.lock"
# 한 폴더 = 한 생성 설정 (H·W·T·NFE·seed): 다른 설정의 옛 영상·점수와 섞지 않음 (폴더 이름에 없는 NFE 까지)
if [[ -f "${GEN_F}" && "$(< "${GEN_F}")" != "${SETTING}" ]]; then
  echo "[${TODO_ID}] 오류: ${GEN_F#"${ROOT}"/} = $(< "${GEN_F}") 로 만든 결과가 있음, 지금 ${SETTING} (섞지 않고 멈춤; 옛 결과를 옮기고 다시)" >&2; exit 2
fi
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
if [[ "${DRY_RUN}" != 1 && "${B19_ALLOW_GEN:-0}" != 1 ]]; then
  echo "[${TODO_ID}] 멈춤: 생성 설정이 확정되지 않음 (${SETTING}). 확정 뒤 B19_ALLOW_GEN=1 로 실행" >&2; exit 2
fi
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN}" != 1 ]]; then
  inside_workdir "${ROOT}/workdir/run.pid"; [[ ! -L "${ROOT}/workdir/run.pid" ]] || { echo "[${TODO_ID}] 오류: workdir/run.pid 가 symlink 임" >&2; exit 2; }
  mkdir -p "$(dirname "${LOG}")"
  DETACH=0 setsid nohup bash "${SELF}" "$@" >> "${LOG}" 2>&1 < /dev/null &
  echo "$! ${TODO_ID}_online $(date -u +%FT%TZ) ${LOG}" >> "${ROOT}/workdir/run.pid"; echo "[${TODO_ID}] 뒤에서 시작 pid $! (log ${LOG})"; exit 0
fi
if [[ "${DRY_RUN}" != 1 ]]; then
  mkdir -p "${EVAL_DIR}" "${RECORD_DIR}/log" "${ARM_ROOT}"
  exec 8>> "${RECORD_DIR}/log/${TODO_ID}.run.lock"
  flock -n 8 || { echo "[${TODO_ID}] 다른 ${TODO_ID} 실행이 돌고 있음" >&2; exit 4; }
fi
source "${ROOT}/shells/others/check/gpu_yield.sh"
T_START=$(date +%s); FAILED=()
finish() {   # finish <판정> <요약>
  [[ "${DRY_RUN}" == 1 ]] && { echo "[${TODO_ID}] DRY_RUN (${1}): 결과 안 씀"; return 0; }
  "${PY}" -c 'import json,os,sys;p,v,s,h=sys.argv[1:];json.dump({"todo":"B19","name":"reference 평가 묶음 (Wan2.2-5B LoRA, online)","verdict":v,"summary":s,"wall_hours":float(h)},open(p+".tmp","w"),ensure_ascii=False,indent=1);os.replace(p+".tmp",p)' \
    "${RES_JSON}" "$1" "$2" "$(awk -v s="$(( $(date +%s) - T_START ))" 'BEGIN{printf "%.2f", s/3600}')" || { echo "[${TODO_ID}] 오류: 판정 json 저장 실패" >&2; exit 1; }
  echo "[${TODO_ID}] $1: $2 → ${RES_JSON#"${ROOT}"/}"
}
die() { echo "[${TODO_ID}] 오류: $1" >&2; finish "실패" "$1"; exit "${2:-1}"; }
run() {   # 뒤에서 돌리고 wait (신호에 바로 반응)
  echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] && return 0
  "$@" & local pid=$!; wait "${pid}"
}
kill_tree() { local c; for c in $(pgrep -P "$1"); do kill_tree "${c}"; kill -TERM "${c}" 2> /dev/null; done; }
trap 'trap - INT TERM; kill_tree $$; wait; finish "중단" "신호를 받아 멈춤 (같은 명령으로 이어서)"; exit 130' INT TERM
gpu() {   # GPU 단계: lock 을 쥔 subshell 안에서 gpu_yield → 명령 (명령에는 lock fd 를 넘기지 않음)
  [[ "${DRY_RUN}" == 1 ]] && { "$@"; return; }
  ( exec 9>> "${GPU_LOCK}" && flock 9 || { echo "[${TODO_ID}] GPU lock 실패: ${GPU_LOCK}" >&2; exit 1; }
    gpu_yield || exit 1
    "$@" 9>&- )
}
outs_ok() {   # outs_ok <a|b|c>: 필수 산출물이 모두 있는지 (없는 첫 파일을 OUT_MISS 에)
  local x; local -a xs; IFS='|' read -r -a xs < <(printf '%s\n' "$1"); OUT_MISS=""
  for x in "${xs[@]}"; do [[ -s "${x}" ]] || { OUT_MISS="${x}"; return 1; }; done
}
stage() {   # stage <arm> <이름> <조건 글> <필수 산출물 a|b|c> <명령…>: 같은 조건 (모델·code·의존성 지문 포함) 으로 끝나고 산출물이 다 있는 단계는 건너뜀. 반환 = 명령의 rc, 끊김이면 멈춤
  local arm="$1" name="$2" sig="$3" out="$4"; shift 4
  local mark="${ARM_ROOT}/${arm}/record/stages/${name}.done" t0 rc
  inside_workdir "${mark}"
  if [[ -f "${mark}" && "${EVAL_ID}" != "${EVAL_ID_OLD:-${EVAL_ID}}" && "${sig}" == *"${EVAL_ID}"* && "$(< "${mark}")" == "${sig/"${EVAL_ID}"/"${EVAL_ID_OLD}"}" ]] && outs_ok "${out}"; then
    [[ "${DRY_RUN}" == 1 ]] || { printf '%s' "${sig}" > "${mark}.tmp" && mv "${mark}.tmp" "${mark}"; }   # 바로 전 판 code 의 완료 표시 → 새 지문으로 (경로 줄만 다름)
  fi
  if [[ -f "${mark}" && "$(< "${mark}")" == "${sig}" ]] && outs_ok "${out}"; then echo "[${TODO_ID}] ${arm} ${name}: 끝남, 건너뜀"; return 0; fi
  t0=$(date +%s); run "$@"; rc=$?
  [[ "${DRY_RUN}" == 1 ]] && return 0
  [[ -f "${ST}" ]] || echo "arm,stage,sec,rc,finished_utc" > "${ST}"
  echo "${arm},${name},$(( $(date +%s) - t0 )),${rc},$(date -u +%FT%TZ)" >> "${ST}"
  case "${rc}" in 130|143|241|254) finish "중단" "${arm} ${name}: 신호로 멈춤 (rc ${rc}; 같은 명령으로 이어서)"; exit 130;; esac   # 241·254 = python 이 받은 -15·-2
  if [[ ${rc} == 0 ]]; then
    outs_ok "${out}" || { echo "[${TODO_ID}] ${arm} ${name}: 출력 없음 ${OUT_MISS}" >&2; return 1; }
    mkdir -p "$(dirname "${mark}")" && printf '%s' "${sig}" > "${mark}.tmp" && mv "${mark}.tmp" "${mark}"
  fi
  return "${rc}"
}
vids_sha() {   # vids_sha <영상 폴더> <이름 …>: caption 목록의 영상 내용 지문 (폴더를 훑지 않음; 없는 파일이면 실패)
  local d="$1"; shift
  ( cd "${d}" && sha256sum -- "$@" ) | sha256sum | cut -c1-16
}
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
PYE=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True nice -n 10 "${PY}")
PYC=(env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY}")
# 지문: 완료 표시를 다시 쓸 수 있는 조건. 가중치 = 파일 이름·크기·mtime (수십 GB 내용 hash 는 하지 않음), code = 내용, 의존성 = env 의 설치 목록
dir_fp() { find -L "$@" -type f -printf '%P %s %T@\n' 2> /dev/null | LC_ALL=C sort | sha256sum | cut -c1-16; }
code_fp() { find -L "$@" -type f \( -name '*.py' -o -name '*.json' -o -name '*.yaml' \) -not -path '*/__pycache__/*' -print0 2> /dev/null | xargs -0 -r sha256sum | _fp_compat | baseline_canon | LC_ALL=C sort -k2 | sha256sum | cut -c1-16; }   # 공식 repo 파일 경로는 옛 꼴로 (repo 자리를 옮겨도 같은 값; 2026-11-27)
pkg_fp() { local p; for p in "$@"; do echo "${p}"; ls -d "$(dirname "$(dirname "${p}")")"/lib/python*/site-packages/*.dist-info 2> /dev/null; done | LC_ALL=C sort | sha256sum | cut -c1-16; }   # 실제로 쓰는 interpreter 의 경로와 설치 목록
# 2026-11-27: 공식 repo 경로를 baseline_dir 로 바꾼 판의 파일 내용 sha (새 판=바로 전 판). FP_SUB=1 이면 code_fp 가 새 판 sha 를 전 판 sha 로 읽음
#   → 바로 전 판으로 만든 run_id.txt·완료 표시를 같은 code 로 인정 (차이가 경로 줄뿐인 것은 diff 로 확인; 파일이 또 바뀌면 sha 가 안 맞아 엄격히 멈춤)
FP_COMPAT=(08416b611513ef35051eafd0598b113a4914694ea3109dc98c236f4d560dfe1d=0e6ae59b0377c22f96f11b0b0aeec40d2c4e0b869da760fe1cf5b8dbb10694a3   # utils_local/physbench/phygenbench_eval.py
           784bd5c28b92385524e548bfd5fe822c66d904d8afb0277af51abd5ebfba854b=6fe5f055eb86a8e5cbd8e7bdfcfaec87ddbec5ec57763f279fd7d4994407fb24)  # utils_local/physbench/videophy_eval.py
_fp_compat() { local x a=(); [[ "${FP_SUB:-0}" == 1 ]] || { cat; return; }; for x in "${FP_COMPAT[@]}"; do a+=(-e "s/^${x%%=*}  /${x#*=}  /"); done; sed "${a[@]}"; }
PGB_PY_REAL="${PGB_PY:-${HOME}/anaconda3/envs/phygen/bin/python}"; PGB_IV2_REAL="${PGB_IV2_PY:-${HOME}/anaconda3/envs/phygen_iv2/bin/python}"   # phygenbench_eval 의 기본값과 같음
GEN_ID="wan $(dir_fp "${WAN}") code $(code_fp utils_local/jepa_reward/gen.py utils_local/jepa_reward/wan.py) pkg $(pkg_fp "${PY}")"
eval_code() { code_fp utils_local/physbench/physical_aware_eval.py utils_local/physbench/videophy_eval.py utils_local/physbench/videophy2_tracks.py utils_local/physbench/vp_runner.py utils_local/physbench/phygenbench_eval.py utils_local/physbench/phygen_stubs "$(baseline_dir PhyGenBench PhyGenEval)" "$(baseline_dir PhyGenBench PhyGenBench)" "$(baseline_dir VideoREPA evaluation)"; }
EVAL_CODE="$(eval_code)"; EVAL_CODE_OLD="$(FP_SUB=1 eval_code)"
EVAL_ID="code ${EVAL_CODE} \
weights $(dir_fp "${CKO}/evaluator/phyeval/videophy_2_auto" "${CKO}/evaluator/phyeval/phygenbench/hf_hub") pkg $(pkg_fp "${PY}" "${PGB_PY_REAL}" "${PGB_IV2_REAL}")"
# 지문이 바뀌면 같은 폴더의 옛 영상·점수를 하위 평가기가 건너뛰어 섞일 수 있음 → 멈춤 (폴더를 옮기거나 다른 SETTING 으로)
EVAL_ID_OLD="code ${EVAL_CODE_OLD} ${EVAL_ID#"code ${EVAL_CODE} "}"   # 바로 전 판 code 의 지문 (같으면 EVAL_ID 와 같음)
RUN_ID="${GEN_ID} | ${EVAL_ID}"; RUN_ID_OLD="${GEN_ID} | ${EVAL_ID_OLD}"; RUN_ID_F="${RECORD_DIR}/run_id.txt"
# 2. [Run]
echo "[${TODO_ID}] gen ${H}×${W}×${T} NFE ${NFE} seed ${EVAL_SEED} batch ${GEN_BATCH} | VideoPhy-2 batch ${VP_BATCH} | PhyGenBench batch ${PGB_BATCH} | out ${OUT}"
for f in "${WAN}/model_index.json" "${VP2_CSV}" "${PGB_CSV}" "${CKO}/evaluator/phyeval/videophy_2_auto" "${CKO}/evaluator/phyeval/phygenbench/hf_hub"; do
  [[ -e "${f}" ]] || die "입력 없음: ${f}" 3
done
# 지문 저장은 필수 입력을 확인한 뒤 (입력이 빠져 실패한 실행의 지문이 남아 다음 실행을 막지 않게)
if [[ "${DRY_RUN}" != 1 ]]; then
  [[ -f "${RUN_ID_F}" && "${RUN_ID}" != "${RUN_ID_OLD}" && "$(< "${RUN_ID_F}")" == "${RUN_ID_OLD}" ]] && echo "[${TODO_ID}] run_id.txt = 경로 줄만 다른 바로 전 판 code → 새 지문으로 갈아씀"
  [[ ! -f "${RUN_ID_F}" || "$(< "${RUN_ID_F}")" == "${RUN_ID}" || "$(< "${RUN_ID_F}")" == "${RUN_ID_OLD}" ]] || die "${RUN_ID_F} 의 모델·code·의존성 지문이 지금과 다름 (옛 결과와 섞지 않음)" 2
  printf '%s' "${RUN_ID}" > "${RUN_ID_F}.tmp" && mv "${RUN_ID_F}.tmp" "${RUN_ID_F}"
  [[ -f "${GEN_F}" ]] || { printf '%s\n' "${SETTING}" > "${GEN_F}.tmp" && mv "${GEN_F}.tmp" "${GEN_F}"; }
fi
run "${PYC[@]}" -m utils_local.physbench.b19_table prompts --vp2 "${VP2_CSV}" --pgb "${PGB_CSV}" --seed "${EVAL_SEED}" --out_dir "${RECORD_DIR}" || die "prompt 목록 실패"
# bench 마다 영상 이름 (= captions_<bench>.csv 의 video 열 = gen --videos_dir 의 이름). 이름에 빈칸·쉼표 없음 (v<hex>_s<seed>.mp4)
declare -A NAMES=(); NV=0
for b in videophy2 phygenbench; do
  NAMES[${b}]=""; f="${RECORD_DIR}/captions_${b}.csv"
  [[ -f "${f}" ]] && while IFS= read -r v; do NAMES[${b}]+="${v} "; NV=$((NV + 1)); done < <(tail -n +2 "${f}" | cut -d, -f1)
done
[[ "${DRY_RUN}" == 1 || ${NV} == 20 ]] || die "caption 목록의 video 가 20 개가 아님 (${NV})"
VALID=(); ARM_LINES=()   # VALID = 이번 실행에서 확인된 (arm, bench) 만 표에 넣음 (실패한 재평가의 옛 json 을 쓰지 않게)
process_arm() {   # process_arm <code> <lora 파일 또는 빈 값>: bench 마다 생성 (results/<prompt_name>/ 에 바로) → 평가. 실패는 FAILED 에 적고 다음으로
  local arm="$1" lora="$2" am="${ARM_ROOT}/$1" b s gen_dir vids cap pr ev sig vsha req bs v outs
  local -a nm
  no_links "${OUT}"
  inside_workdir "${am}" "${am}/record/stages" "${EVAL_DIR}/${arm}"
  for b in videophy2 phygenbench; do
    s="${SET[${b}]}"; gen_dir="$(wd_record "${am}" "${s}")/gen"; vids="$(wd_results "${am}" "${s}")"; ev="$(wd_eval "${am}" "${b}" "${s}")"
    cap="${RECORD_DIR}/captions_${b}.csv"; pr="${RECORD_DIR}/prompts_${b}.csv"; read -r -a nm <<< "${NAMES[${b}]}"
    inside_workdir "${gen_dir}" "${gen_dir}/latents" "${gen_dir}/emb" "${vids}" "${ev}" "$(wd_record "${am}" "${s}")/${b}"
    wd_guard_generation "${am}" "${s}" || { FAILED+=("${arm}:${b}:generation"); continue; }     # results/<prompt_name> 에 다른 seed·해상도 영상을 섞지 않음
    sig="gen ${H}x${W}x${T} nfe ${NFE} seed ${EVAL_SEED} rank ${RANK} ${GEN_ID} prompts $(fsha "${pr}") lora $(fsha "${lora}")"
    outs="${gen_dir}/list.csv"; for v in "${nm[@]}"; do outs+="|${vids}/${v}"; done
    stage "${arm}" "gen_${b}" "${sig}" "${outs}" gpu "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${pr}" --limit_prompts 0 --n_seeds 1 --seed0 "${EVAL_SEED}" \
        --out "${gen_dir}" --videos_dir "${vids}" --H "${H}" --W "${W}" --T "${T}" --nfe "${NFE}" --batch_size "${GEN_BATCH}" --rank "${RANK}" --cpu_offload 1 ${lora:+--lora "${lora}"} \
      || { FAILED+=("${arm}:gen_${b}"); continue; }
    if [[ "${DRY_RUN}" == 1 ]]; then vsha=dry; else vsha="$(vids_sha "${vids}" "${nm[@]}")" || { FAILED+=("${arm}:${b}:videos"); continue; }; fi
    sig="${b} ${EVAL_ID} videos ${vsha} captions $(fsha "${cap}")"
    if [[ "${b}" == videophy2 ]]; then req="${ev}/videophy2.json|${ev}/videophy2_tracks.json|${ev}/videophy2_per_video.csv"; bs="${VP_BATCH}"
    else req="${ev}/phygenbench.json|${ev}/phygenbench_per_video.csv"; bs="${PGB_BATCH}"; fi
    stage "${arm}" "${b}" "${sig}" "${req}" gpu "${PYE[@]}" -m utils_local.physbench.physical_aware_eval --videos "${vids}" --captions "${cap}" \
        --target_dir "${am}" --setting "${s}" --benches "${b}" --batch_size "${bs}" && VALID+=("${arm}"$'\t'"${b}") || FAILED+=("${arm}:${b}")
  done
}
# 강화판 LoRA 가 도중에 끝나면 다음 바퀴에서 더함: 새 arm 이 없을 때까지 목록을 다시 읽음
declare -A SEEN=()
while :; do
  ARMS_TXT="$("${PYC[@]}" -m utils_local.physbench.b19_table arms --lora_root "${LORA_ROOT}" --only "${ONLY_ARMS}")" || die "arm 목록 실패 (LoRA·conf 확인)" 3
  new=0
  while IFS=$'\t' read -r code disp group lora; do
    [[ "${code}" == code || -n "${SEEN[${code}]:-}" ]] && continue
    [[ -z "${ONLY_ARMS}" || ",${ONLY_ARMS}," == *",${code},"* ]] || continue
    SEEN[${code}]=1; new=1; ARM_LINES+=("${code}"$'\t'"${disp}"$'\t'"${group}"$'\t'"${lora}")
    echo "[${TODO_ID}] === ${code} (${disp}) lora=${lora:-없음}"
    process_arm "${code}" "${lora}"
  done < <(printf '%s\n' "${ARMS_TXT}")
  (( new )) || break
done
(( ${#SEEN[@]} > 0 )) || die "돌릴 arm 이 없음 (B19_ARMS=${ONLY_ARMS})" 2
if [[ "${DRY_RUN}" != 1 ]]; then
  { printf 'code\tdisplay\tgroup\tlora\n'; printf '%s\n' "${ARM_LINES[@]}"; } > "${ARMS_TSV}.tmp" && mv "${ARMS_TSV}.tmp" "${ARMS_TSV}"
  { printf 'code\tbench\n'; (( ${#VALID[@]} == 0 )) || printf '%s\n' "${VALID[@]}"; } > "${VALID_TSV}.tmp" && mv "${VALID_TSV}.tmp" "${VALID_TSV}"
fi
run "${PYC[@]}" -m utils_local.physbench.b19_table table --arms "${ARMS_TSV}" --valid "${VALID_TSV}" --eval_dir "${EVAL_DIR}" --setting "${SETTING}" \
    --arm_root "${ARM_ROOT}" --vp2_setting "${SET[videophy2]}" --pgb_setting "${SET[phygenbench]}" || die "표 만들기 실패"
if (( ${#FAILED[@]} > 0 )); then finish "일부 실패" "실패 단계: ${FAILED[*]} (표의 — 칸; 같은 명령으로 다시)"; exit 1; fi
finish "완료" "arm ${#SEEN[@]} 개 평가, 표 ${EVAL_DIR#"${ROOT}"/}/B19_table.md"
echo "[Done] ${TODO_ID}"
