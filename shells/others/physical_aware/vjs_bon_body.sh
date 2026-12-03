#!/bin/bash
# B24 몸통 (online·offline 공통): WMReward 재현·VJS reward 교체. vjs_bon_matches_wmreward_bon.sh 가 TODO_*·B24_* 를 정하고 source.
#   WMReward (CVPR 2026, arXiv 2601.10553, github facebookresearch/WMReward, CC BY-NC 4.0; 사본 utils_local/third_party/WMReward @ f2af537,
#   출처 SOURCE_WMReward.md) 의 Best-of-N (공식 generator_i2v_multinode.py sampling_method 'rejection') 을 바탕 모델 Wan2.2-TI2V-5B 로 재현하고,
#   같은 후보 묶음에서 reward 만 정확 VJS 로 바꾼 arm 을 더한다.
#   ① plan: slot = (prompt, slot seed) 마다 후보 B24_N_CAND 개, 후보 k 의 seed = slot seed + k·B24_SEED_STRIDE (wmreward_bon plan)
#   ② 후보 k 마다 생성 (jepa_reward/gen.py) ③ WMReward surprise (wmreward_bon score, 공식 scorer, ViT-L — 공식 기본 ViT-g 는 내려받지 않음)
#   ④ 정확 VJS (jepa_score/measure.py, 후보 전부) ⑤ arm 마다 선택 (b24_bon select: base = 후보 0, wmreward = argmin surprise, vjs = argmax VJS)
#   ⑥ arm 마다 VideoPhy SA·PC ⑦ 표 (b24_bon table: arm − base 짝 비교)
#   폴더 (workdir 규칙 2026-11-19): 후보 묶음 = workdir/<mode>/exp_main/<ckpt>/_data/physical_aware/bon_cands/<setting>_ncand<N>_stride<S>/
#     {candidates.csv, cand/c<k>/ (gen 출력; 중간 영상), cand_list.csv, wmreward/{scores.jsonl, condition.json}, vjs/, b24_cond.txt}
#     arm method 폴더 = …/<ckpt>/{bon_base, bon_wmreward, bon_vjs}/ncand=<N>/ 의 results/<prompt_name>/ (고른 영상),
#     record/<prompt_name>/<N>/{gen/list.csv, captions.csv, selection.{csv,json}, videophy/}, eval/physical_aware/videophy/<N>/
#     표 …/<ckpt>/_tables/physical_aware/videophy/<setting>/B24/ncand<N>_stride<S>/ (b24_table: pc·sa = 점수 ≥ 0.5 비율, arm − base 짝 차, 원점수 평균 따로), 판정 …/<ckpt>/_runs/physical_aware/B24/eval/B24.json
#   이어 하기: 단계마다 끝난 것을 건너뜀 → 같은 명령. b24_cond.txt (후보 수·seed 간격·생성·VJS·scorer 조건) 가 다르면 멈춤.
B24_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${B24_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_ID}")" || exit 2
TODO_LAYOUT=erc
source "${B24_SH_DIR}/_todo.sh"
need_ori
source "${B24_SH_DIR}/_stage.sh"
# 1. [Parser]
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"; JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
VP1="${B24_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
WM="${ROOT}/utils_local/third_party/WMReward"; WMV="${B24_VJEPA_CKPT:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth}"
CKPT="$(basename "${WAN}")"
for k in PROMPT_SRC BUNDLE N_PROMPTS N_SLOTS SEED0 N_CAND SEED_STRIDE GEN_H GEN_W GEN_T NFE JT JSTRIDE; do v="B24_${k}"; [[ -n "${!v}" ]] || die "${v} 가 비었음" 2; done
[[ "${B24_N_CAND}" =~ ^[1-9][0-9]*$ && "${B24_SEED_STRIDE}" =~ ^[1-9][0-9]*$ && "${B24_N_SLOTS}" =~ ^[1-9][0-9]*$ ]] || die "B24_N_CAND·B24_SEED_STRIDE·B24_N_SLOTS 는 양의 정수" 2
(( B24_N_CAND == 1 || B24_SEED_STRIDE >= B24_N_SLOTS )) || die "B24_SEED_STRIDE (${B24_SEED_STRIDE}) ≥ B24_N_SLOTS (${B24_N_SLOTS}) 여야 후보 seed 가 겹치지 않음" 2
[[ -f "${B24_PROMPT_SRC}" ]] || die "prompt 파일 없음: ${B24_PROMPT_SRC}" 3
for f in "${WAN}/model_index.json" "${JM}/model.safetensors" "${VP1}/pytorch_model.bin" "${WMV}" "${WM}/utils.py"; do
  [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "없음: ${f}" 3
done
SETTING="$(wd_setting "${B24_BUNDLE}" "${B24_SEED0}" "${B24_N_SLOTS}" "${B24_GEN_H}x${B24_GEN_W}x${B24_GEN_T}")" || die "setting 이름 실패" 2
N_SRC="$(PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 /usr/bin/env "${PY}" -c 'import sys; from utils_local.jepa_reward.gen import read_prompts; print(len(read_prompts(sys.argv[1])))' "${B24_PROMPT_SRC}")" \
  || die "prompt 파일을 읽지 못함 (gen.read_prompts): ${B24_PROMPT_SRC}" 2
N_USE=$(( B24_N_PROMPTS > 0 && B24_N_PROMPTS < N_SRC ? B24_N_PROMPTS : N_SRC ))
PN="$(wd_prompt_n "${SETTING}")"; [[ "${PN#first}" == "${N_USE}" ]] || die "묶음 ${B24_BUNDLE} (prompt ${PN}) 과 쓰는 prompt 수 ${N_USE} 가 다름" 2
POOL="$(wd_data "${CKPT}" bon_cands "${SETTING}_ncand${B24_N_CAND}_stride${B24_SEED_STRIDE}")" || die "후보 묶음 폴더 이름 실패" 2
declare -A ADIR=([base]="$(wd_method_dir "${CKPT}" bon_base "ncand=${B24_N_CAND}")" [wmreward]="$(wd_method_dir "${CKPT}" bon_wmreward "ncand=${B24_N_CAND}")" \
                 [vjs]="$(wd_method_dir "${CKPT}" bon_vjs "ncand=${B24_N_CAND}")")
for arm in base wmreward vjs; do [[ -n "${ADIR[${arm}]}" ]] || die "${arm} method 폴더 이름 실패" 2; done
TABLE_DIR="$(wd_table "${CKPT}" videophy "${SETTING}" "${TODO_ID}" "ncand${B24_N_CAND}_stride${B24_SEED_STRIDE}")" || die "표 폴더 이름 실패" 2
WM_HEAD="$(git -C "${WM}" rev-parse HEAD 2>/dev/null || echo none)"
# 생성 checkpoint 내용 지문 (파일 전체 sha256; Codex r3). 파일 목록·크기·mtime 이 같으면 POOL/wan_sha.txt 의 값을 다시 씀 (20 GB 를 매번 읽지 않게)
wan_sha() {
  if [[ "${DRY_RUN}" == 1 ]]; then [[ -f "${POOL}/wan_sha.txt" ]] && sed -n 2p "${POOL}/wan_sha.txt" || echo dry; return; fi   # DRY_RUN: 쓰지 않고 캐시만 (Codex r4)
  local key cache="${POOL}/wan_sha.txt"
  key="$(cd "${WAN}" && find -L . -type f ! -name '*.lock' -printf '%P %s %T@\n' | LC_ALL=C sort | sha256sum | cut -c1-16)" || return 1
  if [[ -f "${cache}" && "$(sed -n 1p "${cache}")" == "${key}" ]]; then sed -n 2p "${cache}"; return; fi
  local h; h="$(cd "${WAN}" && find -L . -type f ! -name '*.lock' -print0 | LC_ALL=C sort -z | xargs -0 sha256sum | sha256sum | cut -c1-16)" || return 1
  mkdir -p "${POOL}" && printf '%s\n%s\n' "${key}" "${h}" > "${cache}.tmp.$$" && mv "${cache}.tmp.$$" "${cache}"; echo "${h}"
}
WAN_SHA="$(wan_sha)" || die "Wan checkpoint 지문 실패: ${WAN}" 3
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
ST="${POOL}/b24_stage_times.csv"
B24_COND="$(printf '%s\n' "prompt_src=$(fsha "${B24_PROMPT_SRC}")" "n_prompts=${N_USE}" "slots=${B24_SEED0} n ${B24_N_SLOTS}" \
  "n_cand=${B24_N_CAND}" "seed_stride=${B24_SEED_STRIDE}" "gen=${B24_GEN_H}x${B24_GEN_W}x${B24_GEN_T} nfe ${B24_NFE}" "wan=${WAN} sha ${WAN_SHA}" \
  "vjs=T ${B24_JT} stride ${B24_JSTRIDE} center sign ${B24_VJS_SIGN}" "vjepa=${JM}" "wmreward=${WM_HEAD} scorer_ckpt=${WMV}" "videophy=${VP1}")"
[[ "${B24_VJS_SIGN}" == 1 ]] || die "B24_VJS_SIGN 은 1 만 (VJS 클수록 좋음)" 2
# 같은 조건 글을 후보 묶음·arm 마다·표 폴더에 (어느 하나라도 다른 조건의 결과가 있으면 쓰기 전에 멈춤; Codex r1)
for d in "${POOL}" "${TABLE_DIR}"; do cond_guard "${d}/b24_cond.txt" "${B24_COND}"; done
for arm in base wmreward vjs; do cond_guard "$(wd_record "${ADIR[${arm}]}" "${SETTING}")/b24_cond.txt" "${B24_COND}"; done
echo "[B24] (${MODE}) ${SETTING}: prompt ${N_USE} × slot ${B24_N_SLOTS} × 후보 ${B24_N_CAND} (seed 간격 ${B24_SEED_STRIDE}) | WMReward ${WM_HEAD:0:7} ViT-L \
| VJS T=${B24_JT} stride ${B24_JSTRIDE} | 후보 ${POOL#"${ROOT}"/}" | tee -a "${LOG}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 2. [Run]
stage plan 0 "${PYC[@]}" -m utils_local.physical_aware.wmreward_bon plan --prompts "${B24_PROMPT_SRC}" --limit_prompts "${N_USE}" --n_seeds "${B24_N_SLOTS}" \
    --seed0 "${B24_SEED0}" --n_cand "${B24_N_CAND}" --seed_stride "${B24_SEED_STRIDE}" --out "${POOL}/candidates.csv" || die "후보 seed 표 실패" 2
for ((k = 0; k < B24_N_CAND; k++)); do
  stage "gen_c${k}" 1 "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${B24_PROMPT_SRC}" --limit_prompts "${N_USE}" \
      --n_seeds "${B24_N_SLOTS}" --seed0 "$(( B24_SEED0 + k * B24_SEED_STRIDE ))" --out "${POOL}/cand/c${k}" --H "${B24_GEN_H}" --W "${B24_GEN_W}" \
      --T "${B24_GEN_T}" --nfe "${B24_NFE}" --batch_size "${B24_GEN_BATCH}" --cpu_offload "${CPU_OFFLOAD:-1}" || die "후보 c${k} 생성 실패 (같은 명령으로 이어서)"
done
stage wmreward 1 "${PYE[@]}" -m utils_local.physical_aware.wmreward_bon score --cands "${POOL}/candidates.csv" --cand_root "${POOL}/cand" \
    --out "${POOL}/wmreward/scores.jsonl" --batch_size "${B24_WM_BATCH}" --vjepa_ckpt "${WMV}" --wm_root "${WM}" || die "WMReward surprise 실패 (같은 명령으로 이어서)"
stage cand_list 0 "${PYC[@]}" -m utils_local.physical_aware.b24_bon cand_list --cands "${POOL}/candidates.csv" --cand_root "${POOL}/cand" --vjs "${POOL}/vjs" --out "${POOL}/cand_list.csv" \
    || die "후보 목록 실패 (2 = VJS 를 잰 뒤 후보 영상이 바뀜)"
stage vjs 1 "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B24_JT}" --stride "${B24_JSTRIDE}" --window center \
    --batch_size "${B24_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${POOL}/cand" --list "${POOL}/cand_list.csv" --out "${POOL}/vjs" \
    || die "정확 VJS 실패 (같은 명령으로 이어서)"
TA=()
for arm in base wmreward vjs; do
  M="${ADIR[${arm}]}"
  wd_set_dirs "${M}" "${SETTING}" || die "${arm}: 폴더 이름 실패 (같은 results 폴더에 다른 생성 조건)" 2
  R="${RECORD_DIR}"
  stage "select_${arm}" 0 "${PYC[@]}" -m utils_local.physical_aware.b24_bon select --rule "${arm}" --cands "${POOL}/candidates.csv" --cand_root "${POOL}/cand" \
      --wm_scores "${POOL}/wmreward/scores.jsonl" --vjs "${POOL}/vjs" --gen_out "${R}/gen" --results "${RESULTS_DIR}" --captions "${R}/captions.csv" \
      --selection "${R}/selection.csv" --vjs_sign "${B24_VJS_SIGN}" || die "${arm} 선택 실패"
  stage "videophy_${arm}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench videophy --videos "${RESULTS_DIR}" --captions "${R}/captions.csv" \
      --ckpt "${VP1}" --eval_dir "${EVAL_VP_DIR}" --record_dir "${R}/videophy" --batch_size "${B24_VP_BATCH}" || die "${arm} VideoPhy 실패 (같은 명령으로 이어서)"
  TA+=(--arm "${arm}=${R}/selection.csv,${EVAL_VP_DIR}/videophy_per_video.csv")
done
stage table 0 "${PYC[@]}" -m utils_local.physical_aware.b24_bon table "${TA[@]}" --out_dir "${TABLE_DIR}" || die "표 실패 (VideoPhy 가 빠졌으면 같은 명령으로 이어서)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${TABLE_DIR}/b24_table.json"; EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$("${PY}" - "${J}" "${ADIR[vjs]}/record" <<'PY'
import json, sys
r = json.load(open(sys.argv[1]))["arms"]
f = lambda x: "n/a" if x is None else f"{x:.3f}"
print(" | ".join(f"{n}: PC {f(v['pc'])} SA {f(v['sa'])} (PC−base {f(v['pc_minus_base'])}, PC 승·무·패 {v['pc_win_tie_loss_vs_base']}), surprise {f(v['surprise'])}, VJS {f(v['vjs'])}"
                 for n, v in r.items()))
PY
)" || die "표 요약 실패 (${J})"
finish "예" "$(cat "${J}")" "구축 완료 (판정은 offline 본 실험) | ${msg}" "${J}" "${TABLE_DIR}/b24_table.csv" "${POOL}/candidates.csv" "${ST}"
