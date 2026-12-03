#!/bin/bash
# =====================================================================================================
# Exp: B2 `검증 실험` JEPA Score 가 physical plausibility 와 대응하는가   (milestone M1, 선행 B1)
# Design: B1 score 를 같은 scene 안에서 타당 대 위반으로 비교 (scene 별 차이의 부호 검정) + 전체 AUROC
# 목적: JEPA Score 가 물리적 타당성을 반영하는 양인지 확인하고자 한다.
# 판정 기준: 예 = 두 집합의 score 가 일관되게 다름 (부호 검정 p<0.05, |AUROC−0.5| ≥ 0.1) / 아니오 = 구분되지 않음
# 선행: B1 (예)
# Run:     bash shells/others/exp_main/physical_aware/full_vjs_separates_phys_v1.sh   (결과 workdir/exp_main/physical_aware/B2/, 요약 research_log/physical_aware/LOOP_RESULTS.md)
# Detach:  DETACH=1 bash shells/others/exp_main/physical_aware/full_vjs_separates_phys_v1.sh   Dry-run: DRY_RUN=1 …   FORCE=1 = 조건부 선행 무시
# Env: (ROOT 에서) bash shells/others/exp_main/physical_aware/full_vjs_separates_phys_v1.sh   (CPU, GPU 불필요)
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../_exp.sh" || exit 2; TODO_TITLE="JEPA Score 가 physical plausibility 와 대응하는가"; TODO_CRITERION="예 = 두 집합의 score 가 일관되게 다름"
source "$(dirname "$0")/_todo.sh"; source "$(dirname "$0")/_cfg.sh"
need_prev B1 must_yes   # B1 이 끝까지 돈 경우 (예) 만: 중단·실패한 측정의 앞부분으로 판정하지 않음 (code review round 1)
GPU_N=0                  # CPU 만 씀
# 같은 SPLIT·T·FPS 의 측정 폴더가 끝났는지 (다른 SPLIT 의 B1.json 이 '예' 여도 이 폴더가 미완이면 멈춤; code review round 2)
if [[ "${DRY_RUN}" != 1 && "${FORCE}" != 1 ]]; then
  miss=$("${PY}" - "${B1_DIR}/B1_list_${SPLIT}.csv" "${B1_OUT}" <<'PY'
import csv, glob, json, os, sys
lst, out = sys.argv[1:3]
try:
    st = json.load(open(os.path.join(out, "progress.json"))).get("status")
except Exception:
    st = None
seen = set()
for f in glob.glob(os.path.join(out, "scores*.jsonl")):
    for l in open(f):
        try:
            seen.add(json.loads(l)["id"])
        except Exception:
            pass
want = [r["video"] for r in csv.DictReader(open(lst))] if os.path.exists(lst) else []
n = sum(v not in seen for v in want)
print(f"{st} {n} {len(want)}")
PY
)
  read -r st nmiss nwant <<< "${miss}"
  [[ "${st}" == completed && "${nmiss}" == 0 && "${nwant}" -gt 0 ]] || \
    die "B1 측정 폴더가 끝나지 않음: ${B1_OUT} (status ${st}, 목록 ${nwant} 중 기록 없음 ${nmiss}). bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh 로 마저 (FORCE=1 로 무시)" 3
fi
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b2_compare --list "${B1_DIR}/B1_list_${SPLIT}.csv" \
    --scores "${B1_OUT}/scores.jsonl" --out "${RES_DIR}/B2_detail.json" \
    --coverage "${B1_DIR}/B1_coverage_${SPLIT}_T=${T}_fps=${FPS}.csv"; rc=$?
[[ ${rc} == 6 ]] && die "complete quartet 0 개: 판단 불가 (B1 측정을 확인)" 6
[[ ${rc} == 0 ]] || die "b2_compare 실패 rc=${rc}"
# 보조: eps 바닥 진단 (가장 작은 singular value 를 뺀 score 와 순위 비교, 저장된 sv/ 사용; 실패해도 판정과 무관)
run env PYTHONPATH="${ORI_DIR}" "${PY}" -m utils_local.jepa_score.analyze floor --run "${B1_OUT}" --out "${RES_DIR}/B2_floor" \
    || echo "[B2] floor 진단 건너뜀"
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${RES_DIR}/B2_detail.json"
finish "$("${PY}" -c "import json;print(json.load(open('$J'))['verdict'])")" "$(cat "$J")" \
       "$("${PY}" -c "import json;print(json.load(open('$J'))['summary'])")" "$J"
