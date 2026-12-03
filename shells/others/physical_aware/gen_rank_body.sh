#!/bin/bash
# B20 몸통 (online·offline 공통): 생성 영상 VJS 측정·상하위 선별. _gen_rank_stage.sh 가 TODO_ID·TODO_NAME·TODO_TITLE·TODO_CRITERION·B20_* 를 정하고 source.
#   ① 생성: 바탕 모델 Wan2.2-TI2V-5B (LoRA 없음), prompt B20_N_PROMPTS 개 (B20_PROMPT_SRC 앞부터) × seed B20_N_SEEDS (B20_SEED0 부터)
#      (jepa_reward/gen.py, 영상은 results/<prompt_name>/ 에 바로; 끝난 영상은 건너뜀)
#   ② 정확 VJS (jepa_score/measure.py, window center, T B20_JT stride B20_JSTRIDE; 끝난 video 는 건너뜀)
#   ③ 순위·상위/하위 k (b20_rank, CPU; VJS 가 빠진 영상이 있으면 목록을 쓰지 않음)
#   폴더: _gen_rank_frame.sh (method vjs_rank). 판정 workdir/<mode>/exp_main/<ckpt>/_runs/physical_aware/B20/eval/B20.json, log …/record/log/B20.log
#   이어 하기: 같은 명령. record/<prompt_name>/<N>/b20_cond.txt (생성·VJS 조건) 가 다르면 멈춤.
B20_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${B20_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_ID}")" || exit 2
TODO_LAYOUT=erc
source "${B20_SH_DIR}/_todo.sh"
need_ori
# 1. [Parser]
source "${B20_SH_DIR}/_gen_rank_frame.sh"; source "${B20_SH_DIR}/_stage.sh"
[[ "${B20_TOPK}" =~ ^[1-9][0-9]*$ ]] || die "B20_TOPK 는 양의 정수" 2
[[ "${B20_VJS_SIGN}" == 1 ]] || die "B20_VJS_SIGN 은 1 만 (VJS 클수록 타당; B21 상관·B28 chosen 과 같은 방향, Codex r1)" 2
(( 2 * B20_TOPK <= B20_N_SEEDS )) || die "상위·하위 ${B20_TOPK} 개씩은 seed ${B20_N_SEEDS} 개 안에서 겹치지 않아야 함" 2
for f in "${WAN}/model_index.json" "${JM}/model.safetensors"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "가중치 없음: ${f}" 3; done
ST="${RECORD_DIR}/b20_stage_times.csv"
cond_guard "${RECORD_DIR}/b20_cond.txt" "${B20_COND_TXT}"
cond_guard "${RECORD_DIR}/b20_rank_cond.txt" "$(printf '%s\n' "topk=${B20_TOPK}" "vjs_sign=${B20_VJS_SIGN}")"   # 순위 설정 (B21·B28 이 읽는 상위·하위 표; 바뀌면 멈춤)
echo "[B20] (${MODE}) ${SETTING}: prompt ${N_USE} × seed ${B20_N_SEEDS} ${B20_GEN_H}×${B20_GEN_W}×${B20_GEN_T} nfe ${B20_NFE} | VJS T=${B20_JT} stride ${B20_JSTRIDE} \
| 상위·하위 ${B20_TOPK} | → ${MDIR#"${ROOT}"/}" | tee -a "${LOG}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
# 2. [Run]
stage gen 1 "${PYE[@]}" -m utils_local.jepa_reward.gen --ckpt "${WAN}" --prompts "${B20_PROMPT_SRC}" --limit_prompts "${N_USE}" --out "${G}" \
    --videos_dir "${RESULTS_DIR}" --n_seeds "${B20_N_SEEDS}" --seed0 "${B20_SEED0}" --H "${B20_GEN_H}" --W "${B20_GEN_W}" --T "${B20_GEN_T}" \
    --nfe "${B20_NFE}" --batch_size "${B20_GEN_BATCH}" --cpu_offload "${CPU_OFFLOAD:-1}" || die "생성 실패 (같은 명령으로 이어서)"
stage vjs_fp 0 "${PYC[@]}" -m utils_local.physical_aware.b20_rank fp --list "${G}/list.csv" --vjs "${VJS_DIR}" \
    || die "영상 지문 확인 실패 (2 = VJS 를 잰 뒤 영상이 바뀜: ${VJS_DIR} 를 옮긴 뒤 다시)"
stage vjs 1 "${PYE[@]}" -m utils_local.jepa_score.measure --model_key "${JM}" --T "${B20_JT}" --stride "${B20_JSTRIDE}" --window center \
    --batch_size "${B20_JBATCH}" --yield_gpu "${YIELD_GPU:-0}" --data_root "${G}" --list "${G}/list.csv" --out "${VJS_DIR}" \
    || die "정확 VJS 실패 (같은 명령으로 이어서)"
stage rank 0 "${PYC[@]}" -m utils_local.physical_aware.b20_rank rank --list "${G}/list.csv" --vjs "${VJS_DIR}" --out_dir "${RANK_DIR}" \
    --k "${B20_TOPK}" --vjs_sign "${B20_VJS_SIGN}" || die "순위 실패 (VJS 가 빠졌으면 같은 명령으로 이어서)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
SJ="${RANK_DIR}/b20_summary.json"; EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
msg="$("${PY}" - "${SJ}" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
pp = "; ".join(f"{k}: VJS {v['mean']:.2f}±{v['std']:.2f} (상위−하위 {v['top_minus_bottom']:.2f})" for k, v in s["per_prompt"].items())
print(f"prompt {s['n_prompts']} × 영상 {s['n_videos']} 순위, 상위·하위 {s['k']} 개씩 | {pp}")
PY
)"
finish "예" "$(cat "${SJ}")" "구축 완료 | ${msg}" "${SJ}" "${RANK_DIR}/b20_ranks.csv" "${RANK_DIR}/b20_top.csv" "${RANK_DIR}/b20_bottom.csv" "${ST}"
