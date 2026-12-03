#!/bin/bash
# B15vp2: VideoREPA 공식 재현 (VideoPhy-2 caption)
# =====================================================================================================
# Exp: B15vp2 (online) VideoPhy-2 공식 caption 으로 CogVideoX-5B · VideoREPA-5B (공개 LoRA) 생성 → VideoPhy-2 평가
#      공식 VideoREPA inference/generate.py 의 videophy2.csv 경로 (caption + upsampled_caption, generate.py:123–129, 193–215) 그대로,
#      online 은 해상도·frame 축소 (사용자 2026-11-17: 384×576×25). 590 caption 중 고르게 B15V_N 개 (59 개마다 1 개).
# 목적: VideoREPA 표 2 (VideoPhy-2 SA·PC) 를 공식 caption 으로 매기기 (B15 의 VideoPhy-2 열은 VideoPhy caption 으로 매긴 참고값)
# 판정: 표만 (VideoPhy-2 SA·PC = 점수 ≥ 4 비율 %, VIDEOPHY2/calculate_mean.py)
# Run: bash shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces_videophy2.sh  (끊기면 같은 명령; 끝난 mp4·점수는 건너뜀)   Dry-run: DRY_RUN=1 …
# GPU: 남의 작업에 양보 — 남의 GPU process 가 없는 상태가 30 분 연속일 때 시작 (shells/others/check/gpu_yield.sh, B15V_IDLE_MIN). 주제 A·B 끼리는 flock ~/tmp/gpu4090.lock 순서만
# 결과 (workdir 규칙 2026-11-18, shells/others/_paths.sh): setting = vp2_<N>_seed42_<H>x<W>x<T>
#      workdir/CogVideoX-5b/{baseline,videorepa_released}/{results/<setting>/, eval/physical_aware/videophy2/<setting>/, record/<setting>/ (gen_conf·captions·B15vp2_gen_cond·videophy/)}
#      표 workdir/CogVideoX-5b/_tables/physical_aware/videophy2/<setting>/B15vp2/{B15vp2_table.md, record/{vp2_pick,vp2_short,vp2_long}.txt}
# =====================================================================================================
set -o pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:$PATH TMPDIR=$HOME/tmp PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
ROOT="$(cd "$(dirname "$0")/../../../../../.." && pwd -P)"; cd "${ROOT}" || exit 1
source "${ROOT}/shells/others/_paths.sh"
PY=$HOME/anaconda3/envs/vd/bin/python; FFMPEG=$HOME/anaconda3/envs/phygen/bin/ffmpeg; LOCK=$HOME/tmp/gpu4090.lock
N="${B15V_N:-10}"; H="${B15V_H:-384}"; W="${B15V_W:-576}"; T="${B15V_T:-25}"; BATCH="${B15V_BATCH:-1}"; VB="${B15V_VP_BATCH:-4}"; IDLE="${B15V_IDLE_MIN:-30}"
OFF="$(baseline_dir VideoREPA inference/videophy2.csv)"; OFF_ID="$(printf '%s' "${OFF}" | baseline_canon)"   # cond 에는 자리와 무관한 옛 꼴 (utils_local/third_party/…)
BASE=ckpt/original_ckpt/ours/CogVideoX-5b; LORA=ckpt/original_ckpt/baselines/videorepa/released/VideoREPA_5B
VP2=ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto
CKPT_NAME="$(basename "${BASE}")"
SETTING="$(wd_setting "vp2_${N}" 42 1 "${H}x${W}x${T}")" || exit 2
TD="$(wd_table "${CKPT_NAME}" videophy2 "${SETTING}" B15vp2)" || exit 2; C="${TD}/record"     # prompt 목록 (setting 공통)
ARMS=(CogVideoX-5B VideoREPA-5B_released)
declare -A AR=() AE=() AC=()
for arm in "${ARMS[@]}"; do
  md="$(wd_method_dir "${CKPT_NAME}" "${arm}")" || exit 2
  wd_set_dirs "${md}" "${SETTING}" || exit 2
  AR[${arm}]="${RESULTS_DIR}"; AE[${arm}]="${EVAL_VP2_DIR}"; AC[${arm}]="${RECORD_DIR}"
  echo "[B15vp2] ${arm} → ${md#"${ROOT}"/} (setting ${SETTING})"
done
run() { echo "+ $*"; [[ "${DRY_RUN:-0}" == 1 ]] || "$@"; }
gpu() { run flock "${LOCK}" "$@"; }
put_cond() {   # put_cond <파일> <글>: 있으면 같아야 함, 없으면 tmp → rename
  if [[ -f "$1" && "$(< "$1")" != "$2" ]]; then echo "[B15vp2] $1 이 지금 설정과 다름 (섞지 않음)" >&2; exit 2; fi
  [[ "${DRY_RUN:-0}" == 1 ]] || { printf '%s\n' "$2" > "$1.tmp" && mv "$1.tmp" "$1"; } || exit 1
}
if [[ "${DRY_RUN:-0}" != 1 ]]; then
  mkdir -p "$C" "$HOME/tmp" || exit 1
  for arm in "${ARMS[@]}"; do mkdir -p "${AR[${arm}]}" "${AE[${arm}]}" "${AC[${arm}]}" || exit 1; done
  # prompt 목록 (공식 csv 의 caption·upsampled_caption 을 줄 맞춰 두 txt 로; 59 개마다 1 개) — 결정적이라 매번 다시 써도 같음
  "$PY" - "$OFF" "$C" "$N" <<'EOF' || { echo "[B15vp2] prompt 목록 실패"; exit 1; }
import csv, os, sys
src, out, n = sys.argv[1], sys.argv[2], int(sys.argv[3])
rows = list(csv.DictReader(open(src, newline="")))
n = min(n, len(rows))
pick = [rows[(i * len(rows)) // n] for i in range(n)]       # 590 개 전체에 고르게 (Codex r1)
step = len(rows) / n
def w(name, lines):
    p = os.path.join(out, name)
    with open(p + ".tmp", "w") as f:
        f.write("\n".join(lines) + "\n")
    os.replace(p + ".tmp", p)
w("vp2_short.txt", [r["caption"].strip() for r in rows])
w("vp2_long.txt", [r["upsampled_caption"].strip().replace("\n", " ") for r in rows])
w("vp2_pick.txt", [r["caption"].strip() for r in pick])
print(f"[B15vp2] {len(rows)} caption 중 {len(pick)} 개 (step {step})")
EOF
  # 양보 (사용자 규칙 2026-11-18, b): 남의 GPU process 가 없는 상태가 IDLE 분 연속 → 시작. 주제 A·B (우리 것) 끼리는 기다리지 않고 flock 순서
  GY="$(wd_shell check/gpu_yield.sh)" || exit 2
  source "${GY}" && IDLE_MIN="${IDLE}" gpu_yield
fi
PSHA="$(sha256sum "$C/vp2_pick.txt" 2>/dev/null | cut -c1-16)"
P=(--prompts "$C/vp2_pick.txt" --videophy_txt "$C/vp2_short.txt" --detailed_txt "$C/vp2_long.txt")
for arm in "${ARMS[@]}"; do
  lp=""; [[ "$arm" == VideoREPA-5B_released ]] && lp="$LORA"
  put_cond "${AC[${arm}]}/B15vp2_gen_cond.txt" "$(printf '%s\n' "base=${BASE}" "lora=${lp}" "prompts=${PSHA:-none}" "src=${OFF_ID} n ${N}" \
    "gen=vrepa_gen ${H}x${W}x${T} offload model encoder ffmpeg" "videophy2=${VP2}")"
  gpu env PYTHONPATH="$ROOT" "$PY" -m utils_local.physbench.vrepa_gen gen --model_path "$BASE" --lora_path "$lp" "${P[@]}" \
      --out_videos "${AR[${arm}]}" --record_dir "${AC[${arm}]}" --height "$H" --width "$W" --num_frames "$T" --batch_size "$BATCH" --offload model \
      --encoder ffmpeg --ffmpeg "$FFMPEG" || { echo "[B15vp2] 실패: $arm 생성 (같은 명령으로 이어서)"; exit 1; }
  # 평가 caption = 공식 VIDEOPHY2/generate_csv.py 처럼 문장 전체 (파일 이름 → caption, 끝 마침표 하나); 파일 이름 = vrepa_gen.video_file (생성에 넣은 긴 prompt 의 hash + seed 42)
  run env PYTHONPATH="$ROOT" "$PY" -c "import csv,os,sys
from utils_local.physbench.vrepa_gen import load_prompts, read_lines, video_file
pick,short,long_,out=sys.argv[1:5]; caps=read_lines(pick); items=load_prompts(pick,short,long_)
with open(out+'.tmp','w',newline='') as f:
    w=csv.writer(f); w.writerow(['video','caption'])
    for c,it in zip(caps,items): w.writerow([video_file(it,42), c.rstrip('.')+'.'])
os.replace(out+'.tmp',out)" "$C/vp2_pick.txt" "$C/vp2_short.txt" "$C/vp2_long.txt" "${AC[${arm}]}/captions.csv" || exit 1
  gpu env PYTHONPATH="$ROOT" "$PY" -m utils_local.physbench.videophy_eval --bench videophy2 --videos "${AR[${arm}]}" --captions "${AC[${arm}]}/captions.csv" \
      --ckpt "$VP2" --eval_dir "${AE[${arm}]}" --record_dir "${AC[${arm}]}/videophy" --batch_size "$VB" || { echo "[B15vp2] 실패: $arm VideoPhy-2"; exit 1; }
done
# 표 (VideoREPA 표 2 열: VideoPhy-2 SA·PC = 점수 ≥ 4 비율 %) → 표 폴더
if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "+ 표: ${TD}/B15vp2_table.md"; echo "[Done] B15vp2 DRY_RUN"; exit 0; fi   # here-document 임시 파일도 만들지 않음
run "$PY" - "$TD" "CogVideoX-5B=${AE[CogVideoX-5B]}" "VideoREPA-5B_released=${AE[VideoREPA-5B_released]}" <<'PYEOF' || exit 1
import json, os, sys
td = sys.argv[1]; rows = []
for spec in sys.argv[2:]:
    arm, d = spec.split("=", 1)                 # 표시 이름에는 '=' 가 없음 (eval 폴더 쪽에 있을 수 있음)
    j = json.load(open(os.path.join(d, "videophy2.json")))
    rows.append(f"| {arm} | {j['n']} | {100 * j['SA']['ge4']:.1f} | {100 * j['PC']['ge4']:.1f} |")
md = "| arm | n | VideoPhy-2 SA ↑ | VideoPhy-2 PC ↑ |\n|---|---|---|---|\n" + "\n".join(rows) + "\n"
p = os.path.join(td, "B15vp2_table.md")
with open(p + ".tmp", "w") as f:
    f.write(md)
os.replace(p + ".tmp", p); print(md)
PYEOF
echo "[Done] B15vp2 → ${TD#"${ROOT}"/}"
