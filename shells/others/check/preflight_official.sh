#!/bin/bash
# =====================================================================================================
# Preflight: 정석 설정 실험 (official_all_models.sh) 전에 필요한 입력이 다 있는지 확인 (읽기만: GPU·network·파일 쓰기·설치 없음, 약 1 분)
#   검사: 바탕 가중치 · V-JEPA 2 · VideoMAEv2 teacher · 평가기 · PhysVid · VideoREPA 공개 LoRA · conda env/python import · prompt/caption 자산 · 학습 clip csv 와 영상
#   출력: 항목마다 [OK] / [없음], 끝에 개수. 하나라도 없으면 exit 1 (없는 것을 한 번에 다 보여 줌).
# Run:     bash shells/others/check/preflight_official.sh        (MODELS="wan wan21 cogvideox" 중 고르기: MODELS="wan21" bash …)
# 환경변수: ROOT (기본 = 이 shell 위에서 utils_local/ 과 shells/ 가 같이 있는 첫 폴더) B_PYTHON PHYSVID_PYTHON PGB_PY PGB_IV2_PY CONDA_ROOT FFMPEG (run_* 와 같은 이름·같은 기본값)
# =====================================================================================================
set -u -o pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH} PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 CUDA_VISIBLE_DEVICES=

# --- ROOT: shell 자기 자리에서 위로 올라가 utils_local/ 과 shells/ 가 둘 다 있는 첫 폴더 (폴더 이름은 적지 않음)
d="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
if [[ -z "${ROOT:-}" ]]; then
  while [[ "${d}" != / ]]; do [[ -d "${d}/utils_local" && -d "${d}/shells" ]] && { ROOT="${d}"; break; }; d="$(dirname "${d}")"; done
fi
[[ -n "${ROOT:-}" && -d "${ROOT}/shells" ]] || { echo "[preflight] ROOT 를 못 찾음 (utils_local/ + shells/)" >&2; exit 2; }

MODELS="${MODELS:-wan wan21 cogvideox}"
for m in ${MODELS}; do case "${m}" in wan|wan21|cogvideox) ;; *) echo "[preflight] MODELS 는 wan · wan21 · cogvideox: ${m}" >&2; exit 2;; esac; done
has() { [[ " ${MODELS} " == *" $1 "* ]]; }

CKO="ckpt/original_ckpt"; A="examples/assets/physical_aware"; EV="${CKO}/evaluator/phyeval"; HUB="${EV}/phygenbench/hf_hub"
NOK=0; NBAD=0; BAD=()
ok()  { printf '  [OK]   %s\n' "$1"; NOK=$((NOK + 1)); }
bad() { printf '  [없음] %s%s\n' "$1" "${2:+  → $2}"; NBAD=$((NBAD + 1)); BAD+=("$1"); }
sec() { printf '\n== %s\n' "$1"; }
_abs() { [[ "$1" == /* ]] && echo "$1" || echo "${ROOT}/$1"; }   # ROOT 기준 상대 또는 절대 (공식 repo 는 ROOT 밖일 수 있음)
chk() { local why="${3:-}"; [[ -e "$(_abs "$1")" ]] && ok "$2 ($1)" || bad "$2 ($1)" "${why}"; }          # chk <ROOT 기준 상대 경로> <이름> [안내]
files() { local p="$1" n="$2" f miss=(); shift 2; for f in "$@"; do [[ -e "${ROOT}/${p}/${f}" ]] || miss+=("${f}"); done   # files <폴더> <이름> <파일…>
  (( ${#miss[@]} == 0 )) && ok "${n} (${p})" || bad "${n} (${p})" "빠진 파일: ${miss[*]}"; }
shards() { local idx="$1" py="$2"   # safetensors index 의 shard 가 모두 있고 비어 있지 않은지
  "${py}" -I -c "
import json,os,sys
i=sys.argv[1]; d=os.path.dirname(i); w=set(json.load(open(i))['weight_map'].values())
b=[f for f in sorted(w) if not os.path.isfile(os.path.join(d,f)) or os.path.getsize(os.path.join(d,f))==0]
print(','.join(b)); sys.exit(1 if b else 0)" "${ROOT}/${idx}"; }
diffusers_dir() { local p="$1" n="$2" parts=("${@:3}") q miss=() ix   # diffusers 폴더: model_index.json + 부품 config + 가중치 (index 가 있으면 shard 전부)
  for q in model_index.json; do [[ -f "${ROOT}/${p}/${q}" ]] || miss+=("${q}"); done
  for q in "${parts[@]}"; do case "${q}" in tokenizer) f=tokenizer_config.json;; scheduler) f=scheduler_config.json;; *) f=config.json;; esac
    [[ -f "${ROOT}/${p}/${q}/${f}" ]] || miss+=("${q}/${f}")
    if [[ "${q}" == tokenizer ]]; then local tk ok_tk=0; for tk in spiece.model tokenizer.json vocab.json; do [[ -s "${ROOT}/${p}/${q}/${tk}" ]] && ok_tk=1; done   # 실제 어휘 파일 (CogVideoX·Wan T5 = spiece.model)
      (( ok_tk )) || miss+=("tokenizer/{spiece.model|tokenizer.json|vocab.json}"); fi; done
  for q in "${parts[@]}"; do
    [[ -d "${ROOT}/${p}/${q}" ]] || continue
    ix="$(ls "${ROOT}/${p}/${q}"/*.safetensors.index.json 2> /dev/null | head -1)"
    if [[ -n "${ix}" ]]; then local m; m="$(shards "${ix#"${ROOT}/"}" "${PY_SYS}")" || miss+=("${q}/shard:${m}")
    else case "${q}" in tokenizer|scheduler) ;; *) [[ -n "$(find -L "${ROOT}/${p}/${q}" -maxdepth 1 -name '*.safetensors' -size +0 2> /dev/null | head -1)" ]] || miss+=("${q}/*.safetensors (비어 있지 않은)");; esac; fi
  done
  (( ${#miss[@]} == 0 )) && ok "${n} (${p})" || bad "${n} (${p})" "빠진 것: ${miss[*]}"; }

# --- python 고르기 (run_* 와 같은 순서: 환경변수 > image python > conda env)
DRY_RUN=1 source "${ROOT}/shells/others/_runtime_env.sh"; CB="${CONDA_ROOT:-${HOME}/anaconda3}"
pick() { local c; for c in "$@"; do [[ -n "${c}" && -x "${c}" ]] && { echo "${c}"; return; }; done; echo "${*: -1}"; }
PY_VD="$(pick "${B_PYTHON:-}" /ddiff-base/py3.10-torch2.9.0/.venv/bin/python /workspace/.venv/bin/python "${VIRTUAL_ENV:-/nonexistent}/bin/python" "$([[ -f /.dockerenv ]] && command -v python3)" "${CB}/envs/vd/bin/python" "$(command -v python3)")"
PY_PV="$(pick "${PHYSVID_PYTHON:-}" "${CB}/envs/physvid/bin/python" "${PY_VD}")"; PY_PG="$(pick "${PGB_PY:-}" "${CB}/envs/phygen/bin/python" "${PY_VD}")"; PY_IV="$(pick "${PGB_IV2_PY:-}" "${CB}/envs/phygen_iv2/bin/python" "${PY_VD}")"
PY_SYS="${PY_VD}"; [[ -x "${PY_SYS}" ]] || PY_SYS="$(command -v python3 || echo python3)"
echo "[preflight] ROOT=${ROOT}"; echo "[preflight] MODELS=${MODELS}"; echo "[preflight] python vd=${PY_VD}"

sec "1. 바탕 가중치"
if has wan; then diffusers_dir "${CKO}/ours/Wan2.2-TI2V-5B-Diffusers" "Wan2.2-TI2V-5B-Diffusers (5B 바탕)" transformer vae text_encoder tokenizer scheduler; fi
if has wan21; then
  files "${CKO}/ours/Wan2.1-T2V-1.3B" "Wan2.1-T2V-1.3B 원본 (변환 입력)" config.json diffusion_pytorch_model.safetensors models_t5_umt5-xxl-enc-bf16.pth Wan2.1_VAE.pth google/umt5-xxl/spiece.model
  diffusers_dir "${CKO}/ours/Wan2.1-T2V-1.3B-Diffusers" "Wan2.1-T2V-1.3B-Diffusers (변환본)" transformer vae text_encoder tokenizer scheduler
  [[ -f "${ROOT}/${CKO}/ours/Wan2.1-T2V-1.3B-Diffusers/model_index.json" ]] || echo "         → 변환본이 없거나 덜 됨: convert_wan21_diffusers.sh 를 먼저 (bash shells/others/check/convert_wan21_diffusers.sh; Wan2.1 원본 + Wan2.2-5B text_encoder 가 입력, CPU 만, 약 18 GB)"
fi
if has cogvideox; then diffusers_dir "${CKO}/ours/CogVideoX-5b" "CogVideoX-5b" transformer vae text_encoder tokenizer scheduler; fi
files "${CKO}/vjepa2-vitl-fpc64-256" "V-JEPA 2 ViT-L (proxy)" config.json model.safetensors
files "${CKO}/baselines/videorepa/teacher/VideoMAEv2" "VideoMAEv2 teacher (VideoREPA 학습)" vit_b_k710_dl_from_giant.pth

sec "2. 평가기"
for e in videocon_physics videophy_2_auto; do
  files "${EV}/${e}" "${e}" config.json tokenizer.model model.safetensors.index.json
  [[ -f "${ROOT}/${EV}/${e}/model.safetensors.index.json" ]] && { m="$(shards "${EV}/${e}/model.safetensors.index.json" "${PY_SYS}")" && ok "${e} shard 전부" || bad "${e} shard" "빠진 shard: ${m}"; }
done
declare -A HF=([bert]=models--bert-large-uncased [flan_t5]=models--google--flan-t5-xxl [siglip]=models--google--siglip-so400m-patch14-384 [llava]=models--lmms-lab--llava-next-interleave-qwen-7b-dpo
  [clip]=models--openai--clip-vit-large-patch14 [clip336]=models--openai--clip-vit-large-patch14-336 [iv2]=models--OpenGVLab--InternVideo2-Stage2_1B-224p-f4 [clip_flant5]=models--zhiqiulin--clip-flant5-xxl)
declare -A PGB_REV_KEY=([bert]=bert [flan_t5]=flan_cfg [siglip]=siglip [llava]=llava [clip]=clip [clip336]=clip336 [iv2]=iv2 [clip_flant5]=flant5)   # phygenbench_eval.REVS 의 key
REVS_TXT="$("${PY_SYS}" -I -c "import ast,sys
t=ast.parse(open(sys.argv[1],encoding='utf-8').read())
r=[n.value for n in t.body if isinstance(n,ast.Assign) and any(getattr(x,'id','')=='REVS' for x in n.targets)]
print(' '.join(f'{k}={v}' for k,v in ast.literal_eval(r[0]).items()))" "${ROOT}/utils_local/physbench/phygenbench_eval.py" 2> /dev/null)"   # 평가기가 실제로 쓰는 revision (Codex 261120 r2)
declare -A PGB_REV=(); for kv in ${REVS_TXT}; do PGB_REV[${kv%%=*}]="${kv#*=}"; done
for k in bert flan_t5 siglip llava clip clip336 iv2 clip_flant5; do   # PhyGenBench 공개 경로의 8 모델 (hf_hub 캐시): snapshots 아래에 가중치 파일이 있어야 함 (링크 끊김 포함)
  rev="${PGB_REV[${PGB_REV_KEY[$k]}]:-}"; [[ -n "${rev}" ]] || { bad "phygenbench ${k}" "phygenbench_eval.REVS 를 못 읽음"; continue; }
  ref="$(cat "${ROOT}/${HUB}/${HF[$k]}/refs/main" 2> /dev/null)"
  [[ "${ref}" == "${rev}" ]] || { bad "phygenbench ${k} (${HUB}/${HF[$k]})" "refs/main (${ref:-없음}) ≠ 평가기 revision ${rev}"; continue; }
  p="${ROOT}/${HUB}/${HF[$k]}/snapshots/${rev}"
  n="$(find -L "${p}" -type f \( -name '*.safetensors' -o -name '*.bin' -o -name '*.pt' -o -name '*.pth' \) -size +0 2> /dev/null | wc -l)"
  [[ "${k}" == flan_t5 ]] && { n="$(find -L "${p}" -name config.json 2> /dev/null | wc -l)"; }   # 공식 code 는 이 모델의 config.json 만 읽음 (가중치 없음이 정상)
  if (( n == 0 )); then bad "phygenbench ${k} (${HUB}/${HF[$k]})" "snapshots 아래 가중치 없음"; continue; fi
  mi=""; ixs=(); [[ "${k}" == flan_t5 ]] || mapfile -t ixs < <(find -L "${p}" \( -name model.safetensors.index.json -o -name pytorch_model.bin.index.json \) 2> /dev/null)   # shard 로 나뉜 모델: index 하나는 shard 가 다 있어야 함 (Codex 261120 r1)
  if (( ${#ixs[@]} > 0 )); then mi="빠진 shard"; for ix in "${ixs[@]}"; do m="$(shards "${ix#"${ROOT}/"}" "${PY_SYS}")" && { mi=""; break; }; mi="빠진 shard: ${m}"; done; fi
  [[ -z "${mi}" ]] && ok "phygenbench ${k} (${HUB}/${HF[$k]}, 가중치 ${n} 개${ixs:+, index shard 전부})" || bad "phygenbench ${k} (${HUB}/${HF[$k]})" "${mi}"
done
chk "${EV}/phygenbench/clip-vit-large-patch14/model.safetensors" "phygenbench CLIP L/14 (별도 폴더)"
files "${EV}/pgml/clip-vit-base-patch32" "PGML 식 지표 CLIP ViT-B/32 (b5_metrics --clip_model; EvalCrafter 공식)" config.json preprocessor_config.json tokenizer_config.json vocab.json merges.txt
[[ -s "${ROOT}/${EV}/pgml/clip-vit-base-patch32/pytorch_model.bin" || -s "${ROOT}/${EV}/pgml/clip-vit-base-patch32/model.safetensors" ]] && ok "PGML CLIP 가중치 (pytorch_model.bin 또는 model.safetensors)" || bad "PGML CLIP 가중치 (${EV}/pgml/clip-vit-base-patch32)" "pytorch_model.bin·model.safetensors 둘 다 없음"

sec "3. baseline 입력"
if has wan21; then
  R="${CKO}/baselines/physvid/released"
  chk "${R}/physvid.pt" "PhysVid physvid.pt (약 20 GB)"; chk "${R}/SOURCE.json" "PhysVid SOURCE.json"
  files "${R}/VideoLLaMA3-7B" "VideoLLaMA3-7B (PhysVid 구간 prompt VLM)" config.json SOURCE.json model.safetensors.index.json
  [[ -f "${ROOT}/${R}/VideoLLaMA3-7B/model.safetensors.index.json" ]] && { m="$(shards "${R}/VideoLLaMA3-7B/model.safetensors.index.json" "${PY_SYS}")" && ok "VideoLLaMA3-7B shard 전부" || bad "VideoLLaMA3-7B shard" "빠진 shard: ${m}"; }
fi
if has cogvideox; then chk "${CKO}/baselines/videorepa/released/VideoREPA_5B/pytorch_lora_weights.safetensors" "VideoREPA-5B 공개 LoRA"; fi

sec "4. conda env / python (CUDA_VISIBLE_DEVICES= 로 import 만)"
imp() { local n="$1" py="$2"; shift 2; local out   # imp <이름> <python> <module…>
  [[ -x "${py}" ]] || { bad "env ${n}: python (${py})" "env 없음"; return; }
  out="$("${py}" -W ignore -c "import sys,importlib
bad=[]
for m in sys.argv[1:]:
    try: importlib.import_module(m)
    except Exception as e: bad.append(m+':'+type(e).__name__)
print(' '.join(bad)); sys.exit(1 if bad else 0)" "$@" 2> /dev/null)" && ok "env ${n} (${py}): $*" || bad "env ${n} (${py})" "import 실패: ${out:-python 실행 실패}"; }
imp vd "${PY_VD}" torch diffusers transformers peft accelerate decord cv2 numpy
imp phygen "${PY_PG}" torch transformers cv2 decord numpy
imp phygen_iv2 "${PY_IV}" torch transformers cv2 numpy
has wan21 && imp physvid "${PY_PV}" torch diffusers transformers outlines accelerate
FF="${FFMPEG:-$(command -v ffmpeg || ls "${CB}"/envs/*/bin/ffmpeg 2> /dev/null | head -1)}"
[[ -n "${FF}" && -x "${FF}" ]] && ok "ffmpeg (${FF})" || bad "ffmpeg" "영상 encode 에 필요 (PATH 또는 FFMPEG=)"

sec "5. prompt · caption 자산"
csvn() { "${PY_SYS}" -I -c "import csv,sys;print(len(list(csv.DictReader(open(sys.argv[1],newline='')))))" "${ROOT}/$1" 2> /dev/null; }
nl() { local f; f="$(_abs "$1")"; local n; [[ -f "${f}" ]] || { bad "$2 ($1)" "파일 없음"; return; }; n="$(grep -c . "${f}")"; [[ "${n}" == "$3" ]] && ok "$2 ${n} 줄 ($1)" || bad "$2 ($1)" "${n} 줄 (기대 $3)"; }
nr() { local f="${ROOT}/$1" n; [[ -f "${f}" ]] || { bad "$2 ($1)" "파일 없음"; return; }; n="$(csvn "$1")"; [[ "${n}" == "$3" ]] && ok "$2 ${n} 행 ($1)" || bad "$2 ($1)" "${n:-읽기 실패} 행 (기대 $3)"; }
source "${ROOT}/shells/others/_paths.sh" || exit 2   # baseline_dir
nl "$(baseline_dir VideoREPA evaluation/videophy/videophy.txt)" "VideoPhy prompt" 344
nr "${A}/videophy2/full.csv" "VideoPhy-2 caption" 590
nr "${A}/phygenbench/full.csv" "PhyGenBench prompt" 160
chk "$(baseline_dir PhyGenBench)" "PhyGenBench 공식 code (PhyGenEval)"
has wan21 && chk "$(baseline_dir PhysVid)" "PhysVid 공식 code"

sec "6. 학습 clip csv 와 영상"
CLIPS="${A}/b3c_train_clips.csv"
if [[ "${TRAIN_SCALE:-auto}" != fixed ]]; then   # 기본 실행은 OpenVid 를 세어 학습 목록을 만듦 (_train_scale.sh 와 같은 조건)
  for t in $(has wan21 && echo 81; has wan && echo 121; has cogvideox && echo 49); do
    n="$(cd "${ROOT}" && env PYTHONPATH="${ROOT}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${PY_SYS}" -m utils_local.check.count_openvid --root "${OPENVID_ROOT:-datasets/openvid}" ${OPENVID_META:+--meta "${OPENVID_META}"} --min_frames "${t}" --max_clips "${MAX_CLIPS:-64000}" --count_only 1 2> /dev/null)"
    [[ "${n}" =~ ^[0-9]+$ ]] && (( n >= ${TRAIN_BATCH:-4} )) && ok "OpenVid 학습 clip ${n} 개 (T ≥ ${t})" || bad "OpenVid 학습 clip (T ≥ ${t})" "${n:-셀 수 없음} (OPENVID_ROOT·OPENVID_META 확인)"
  done
elif [[ -f "${ROOT}/${CLIPS}" ]]; then
  r="$("${PY_SYS}" -I -c "
import csv,os,sys
root,p=sys.argv[1:3]; rows=list(csv.DictReader(open(os.path.join(root,p),newline='')))
miss=[r['path'] for r in rows if not os.path.isfile(os.path.join(root,r['path'])) or os.path.getsize(os.path.join(root,r['path']))==0]
print(len(rows),len(miss),' '.join(miss[:3])); sys.exit(1 if miss or not rows else 0)" "${ROOT}" "${CLIPS}" 2> /dev/null)" \
    && ok "학습 clip csv ${r%% *} 개, 영상 전부 있음 (${CLIPS})" || bad "학습 clip 영상 (${CLIPS})" "행 수 · 없는 영상 수 · 예: ${r:-읽기 실패} (datasets/ 를 ROOT 에 옮겼는지)"
else bad "학습 clip csv (${CLIPS})"; fi

printf '\n== 요약: OK %d · 없음 %d\n' "${NOK}" "${NBAD}"
if (( NBAD > 0 )); then printf '   없는 항목:\n'; printf '   - %s\n' "${BAD[@]}"; echo "[preflight] 실패: 위 항목을 채운 뒤 다시 (같은 명령)"; exit 1; fi
echo "[Done] preflight_official: 모두 있음 → bash shells/offline/exp_main/_all/official_all_models.sh"
