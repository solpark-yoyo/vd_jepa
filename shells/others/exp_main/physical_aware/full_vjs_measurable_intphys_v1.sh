#!/bin/bash
# =====================================================================================================
# Exp: B1 `실험 구축` 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline   (meeting 261105, milestone M0)
# Design: IntPhys 2 (Main, 1,012 video; type 열 *_Possible = 타당, *_Impossible = 위반) → 목록 csv → video 마다 JEPA-SCORE
#         (utils_local.jepa_score.measure, V-JEPA 2 ViT-L, T=16 fps=4 center window). 이어 하기: 잰 video 는 건너뜀.
# 목적: JEPA Score 와 physical plausibility 를 비교할 data 와 측정 도구를 마련하고자 한다.
# 판정 기준: 두 집합 모두 video 별 score 가 나옴
# 선행: 없음
# Run:     bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh   (결과 workdir/exp_main/physical_aware/B1/, 요약 research_log/physical_aware/LOOP_RESULTS.md)
# Detach:  DETACH=1 bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# Env: (ROOT 에서) PS_DATA_ROOT=<IntPhys2 상위> CUDA_VISIBLE_DEVICES=0 bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh
#   시험: LIMIT_SCENES=5 SPLIT=Debug. license CC BY-NC 4.0 (평가 목적만) → 학습 (B3·B4) 에는 쓰지 않음.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../_exp.sh" || exit 2; TODO_TITLE="물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline"; TODO_CRITERION="두 집합 모두 video 별 score 가 나옴"
source "$(dirname "$0")/_todo.sh"; source "$(dirname "$0")/_cfg.sh"
# 1. [Parser]
[[ -f "${IP2}/metadata.csv" || "${DRY_RUN}" == 1 ]] || die "IntPhys 2 없음: ${IP2}/metadata.csv (PS_DATA_ROOT 또는 IP2_ROOT)" 3
[[ -n "${MODEL_KEY:-}" || "${DRY_RUN}" == 1 ]] || die "V-JEPA 2 가중치 없음 (MODEL_KEY=…)" 3
LIST="${B1_DIR}/B1_list_${SPLIT}.csv"
# 2. [Run]
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b1_list --meta "${IP2}/metadata.csv" --out "${LIST}" \
    --limit_scenes "${LIMIT_SCENES:-0}" --n_scenes "${N_SCENES:-0}" --seed "${SCENE_SEED:-0}" --n_videos "${N_VIDEOS:-0}" || die "목록 실패"
COV="${B1_DIR}/B1_coverage_${SPLIT}_T=${T}_fps=${FPS}.csv"   # 위반 시점이 측정 window 안인지 (CPU, 이어 하기)
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b1_coverage --list "${LIST}" --data_root "${IP2}" --out "${COV}" \
    --T "${T}" --fps "${FPS}" || die "coverage 실패"
cd "${ORI_DIR}" || die "cd ${ORI_DIR}"
# B1_MAX_HOURS (기본 18, 계획서 예산 줄): 이 측정 폴더에서 누적한 measure 시간 (${B1_OUT}/b1_budget.json) 이 넘으면 멈춤.
#   이어 하기 때는 남은 시간만 준다 (잰 video 는 남고 같은 명령으로 이어짐). Debug 시험은 폴더가 달라 따로 센다.
BUDGET="${B1_OUT}/b1_budget.json"; [[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${B1_OUT}"   # DRY_RUN 은 아무것도 만들지 않음 (Codex 261120 r4)
used=$("${PY}" -c "import json,sys;print(int(json.load(open(sys.argv[1])).get('used_s',0)))" "${BUDGET}" 2>/dev/null || echo 0)
left=$(awk -v h="${B1_MAX_HOURS:-18}" -v u="${used}" 'BEGIN{printf "%d", h*3600-u}')
if [[ "${DRY_RUN}" != 1 && ${left} -le 0 ]]; then
  finish "중단" "{\"used_hours\": $(awk -v u="${used}" 'BEGIN{printf "%.2f", u/3600}')}" "B1 시간 상한 ${B1_MAX_HOURS:-18} h 를 이미 씀 (${BUDGET}); B1_MAX_HOURS 를 늘리거나 N_SCENES 로 줄이기" "${BUDGET}"
  exit 124
fi
t0=$(date +%s); saved=0
GPU_N=$([[ "${DEVICE:-cuda}" == cpu ]] && echo 0 || echo 1)
save_budget() {  # 이번 measure 시간을 누적에 더함 (정상 끝·시간 상한·INT/TERM 모두, 한 번만)
  [[ "${DRY_RUN}" == 1 || ${saved} == 1 ]] && return 0; saved=1
  "${PY}" -c "import json,sys;json.dump({'used_s': int(sys.argv[2]), 'max_hours': float(sys.argv[3]), 'device': sys.argv[4]}, open(sys.argv[1],'w'))" \
    "${BUDGET}" "$(( used + $(date +%s) - t0 ))" "${B1_MAX_HOURS:-18}" "${DEVICE:-cuda}"
}
trap 'save_budget; finish "중단" "null" "신호를 받아 멈춤 (누적 시간 저장, 같은 명령으로 이어서)"; exit 130' INT TERM
run env HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 timeout --signal=TERM "${left}" \
    "${PY}" -m utils_local.jepa_score.measure --data_root "${IP2}" --list "${LIST}" \
    --model_key "${MODEL_KEY:-?}" --out "${B1_OUT}" --T "${T}" --fps "${FPS}" --window center --batch_size "${BATCH}" \
    --device "${DEVICE:-cuda}"; rc=$?
save_budget
mh=$("${PY}" -c "import json,sys;print(round(json.load(open(sys.argv[1]))['used_s']/3600,3))" "${BUDGET}" 2>/dev/null || echo null)
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
read -r npos nneg nlist <<< "$("${PY}" - "${LIST}" "${B1_OUT}/scores.jsonl" <<'PY'
import csv, json, math, os, sys
lab = {r["video"]: r["label"] for r in csv.DictReader(open(sys.argv[1]))}
ok = []
for l in (open(sys.argv[2]) if os.path.exists(sys.argv[2]) else []):
    try:
        r = json.loads(l)
    except json.JSONDecodeError:
        continue  # 끊긴 마지막 줄
    if r.get("score") is not None and math.isfinite(r["score"]):
        ok.append(r["id"])
print(sum(lab.get(i) == "1" for i in ok), sum(lab.get(i) == "0" for i in ok), len(lab))
PY
)"
if [[ ${rc} == 124 ]]; then
  finish "중단" "{\"scored_possible\": ${npos:-0}, \"scored_impossible\": ${nneg:-0}, \"listed\": ${nlist:-0}, \"measure_hours_total\": ${mh}}" \
    "시간 상한 B1_MAX_HOURS=${B1_MAX_HOURS:-18} h 도달: score 타당 ${npos} · 위반 ${nneg} / 목록 ${nlist} (같은 명령으로 이어서)" "${LIST}" "${COV}" "${B1_OUT}"
  exit 124
fi
[[ ${rc} == 0 ]] || die "measure 실패 rc=${rc} (75 = 다른 GPU 작업·RAM 부족으로 쉼; 다시 실행하면 이어서)" "${rc}"
v=$([[ ${npos:-0} -gt 0 && ${nneg:-0} -gt 0 ]] && echo 예 || echo 아니오)
finish "${v}" "{\"scored_possible\": ${npos:-0}, \"scored_impossible\": ${nneg:-0}, \"listed\": ${nlist:-0}, \"measure_hours_total\": ${mh}}" "score 가 나온 video 타당 ${npos} · 위반 ${nneg}" "${LIST}" "${COV}" "${B1_OUT}"
