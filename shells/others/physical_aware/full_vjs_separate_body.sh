#!/bin/bash
# B2 몸통 (online·offline 공통, CPU). full_vjs_separates_phys.sh 가 source.
#   B1 의 목록·score → 짝 차이 표·짝 검정·그림 (b2_pairs, 보조) → 판정 (b2_compare: complete quartet scene 의 부호 검정 + AUROC)
#   → eps 바닥 진단 (analyze floor, 보조).
#   폴더: workdir/<MODE>/physical_aware/B2/{B2.json, B2_detail.json, B2_pairs.{csv,json,png}, B2_floor/, log/B2.log}
#   이어 하기: B2_inputs.json (목록·coverage·B1 scores*.jsonl 의 sha256 과 SPLIT·T·FPS) 가 지금 입력과 같고 B2.json 판정이 실패·중단이
#     아니면 건너뜀 (FORCE=1 로 다시; 판단 불가면 exit 6 그대로). 전체가 수 초.
#   B1 을 NGPU>1 로 쟀으면 (scores_s<k>of<n>.jsonl) shard 를 B2/scores_merged.jsonl 로 합쳐 b2_pairs·b2_compare 에 넘김
#     (같은 id 는 유한 score 인 마지막 줄; 없으면 마지막 줄).
TODO_TITLE="JEPA Score 가 physical plausibility 와 대응하는가"; TODO_CRITERION="예 = 두 집합의 score 가 일관되게 다름 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치)"
source "$(dirname "${BASH_SOURCE[0]}")/_todo.sh"; source "${COMMON_DIR}/_paths.sh" || { echo "Error: ${COMMON_DIR}/_paths.sh" >&2; exit 1; }
# 1. [Parser]
need_prev B1 must_yes
GPU_N=0
SC="${B1_OUT}/scores.jsonl"; J="${RES_DIR}/B2_detail.json"; LST="${B1_DIR}/B1_list_${SPLIT}.csv"
COV="${B1_DIR}/B1_coverage_${SPLIT}_T=${T}_fps=${FPS}.csv"; FP="${RES_DIR}/B2_inputs.json"
SHARDS=("${B1_OUT}"/scores_s*of*.jsonl); [[ -e "${SHARDS[0]}" ]] || SHARDS=()
if [[ "${DRY_RUN}" != 1 && "${FORCE}" != 1 ]]; then   # 같은 SPLIT·T·FPS 의 B1 측정 폴더가 끝났는지 (목록 모든 video 에 유한 score)
  miss=$("${PY}" - "${LST}" "${B1_OUT}" <<'PY'
import csv, glob, json, math, os, sys
lst, out = sys.argv[1:3]
sts = []
for f in sorted(glob.glob(os.path.join(out, "progress*.json"))):  # shard 마다 progress_s<k>of<n>.json
    try:
        sts.append(json.load(open(f)).get("status"))
    except Exception:
        pass
st = "completed" if "completed" in sts else (",".join(map(str, sts)) or None)  # 전부 잰 것은 아래 기록 없음 0 으로 확인
seen = set()
for f in glob.glob(os.path.join(out, "scores*.jsonl")):
    for l in open(f):
        try:
            r = json.loads(l); v = r.get("score")
        except Exception:
            continue
        if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v):  # score null·NaN 은 잰 것이 아님
            seen.add(r["id"])
want = [r["video"] for r in csv.DictReader(open(lst))] if os.path.exists(lst) else []
print(f"{st} {sum(v not in seen for v in set(want))} {len(set(want))}")
PY
)
  read -r st nmiss nwant <<< "${miss}"
  [[ "${st}" == completed && "${nmiss}" == 0 && "${nwant}" -gt 0 ]] || \
    die "B1 측정 폴더가 끝나지 않음: ${B1_OUT} (status ${st}, 목록 ${nwant} 중 유한 score 없음 ${nmiss}). bash ${SELF}/full_vjs_measurable_intphys.sh 로 마저 (FORCE=1 로 무시)" 3
fi
fingerprint() {  # 판정을 정하는 입력 전부 → 한 줄 json
  "${PY}" - "${LST}" "${COV}" "${B1_OUT}" "${SPLIT}" "${T}" "${FPS}" <<'PY'
import glob, hashlib, json, os, sys
lst, cov, out, split, T, fps = sys.argv[1:7]
def sha(p):
    if not os.path.exists(p):
        return None
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()[:16]
print(json.dumps({"b2_version": 2, "split": split, "T": T, "fps": fps, "list": sha(lst), "coverage": sha(cov),
                  "scores": {os.path.basename(f): sha(f) for f in sorted(glob.glob(os.path.join(out, "scores*.jsonl")))}},
                 sort_keys=True))
PY
}
cached_ok() {  # B2.json·B2_detail.json·B2_pairs.json 이 읽히고 판정이 예·아니오·판단 불가이며 둘이 같음
  "${PY}" - "${RES_JSON}" "${J}" "${RES_DIR}/B2_pairs.json" <<'PY'
import json, sys
try:
    r, d, p = (json.load(open(f)) for f in sys.argv[1:4])
except Exception:
    sys.exit(1)
ok = r.get("verdict") in ("예", "아니오", "판단 불가") and r.get("verdict") == d.get("verdict") and "n_pairs" in p
sys.exit(0 if ok else 1)
PY
}
if [[ "${DRY_RUN}" != 1 && "${FORCE}" != 1 && -f "${RES_JSON}" && -f "${J}" && -f "${FP}" ]] && cached_ok \
   && [[ "$(fingerprint)" == "$(cat "${FP}")" ]]; then
  echo "[B2] 이미 끝남 (입력 fingerprint 같음): ${RES_JSON#"${ROOT}"/} (FORCE=1 로 다시)" | tee -a "${LOG}"
  trap - INT TERM
  grep -q '"verdict": "판단 불가"' "${RES_JSON}" && exit 6
  exit 0
fi
[[ "${DRY_RUN}" == 1 || -f "${SC}" || ${#SHARDS[@]} -gt 0 ]] || die "B1 score 파일 없음: ${SC}" 3
if [[ "${NGPU:-1}" -gt 1 || ${#SHARDS[@]} -gt 0 ]]; then   # shard → 한 파일 (id 는 shard 끼리 겹치지 않음; 끊긴 줄은 버림)
  SC="${RES_DIR}/scores_merged.jsonl"
  echo "+ merge ${B1_OUT}/scores*.jsonl → ${SC}" | tee -a "${LOG}"
  if [[ "${DRY_RUN}" != 1 ]]; then
    "${PY}" - "${B1_OUT}" "${SC}" <<'PY' || die "shard 합치기 실패"
import glob, json, math, os, sys
fin = lambda v: isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)
best = {}   # id → 줄: 유한 score 인 마지막 줄 (null 뒤에 다시 잰 값이 있으면 그것), 없으면 마지막 줄
for f in sorted(glob.glob(os.path.join(sys.argv[1], "scores*.jsonl"))):
    for l in open(f):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        i = r.get("id")
        if i is not None and (fin(r.get("score")) or not fin((best.get(i) or {}).get("score"))):
            best[i] = r
with open(sys.argv[2] + ".tmp", "w") as o:
    for r in best.values():
        o.write(json.dumps(r) + "\n")
os.replace(sys.argv[2] + ".tmp", sys.argv[2])
print(f"[B2] merged {len(best)} ids → {sys.argv[2]}")
PY
  fi
fi
# 2. [Run]
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b2_pairs --list "${B1_DIR}/B1_list_${SPLIT}.csv" \
    --scores "${SC}" --out_dir "${RES_DIR}" --coverage "${COV}" || die "b2_pairs 실패"
run env PYTHONPATH="${ROOT}" "${PY}" -m utils_local.physical_aware.b2_compare --list "${B1_DIR}/B1_list_${SPLIT}.csv" \
    --scores "${SC}" --out "${J}" --coverage "${COV}"; rc=$?
[[ ${rc} == 0 || ${rc} == 6 ]] || die "b2_compare 실패 rc=${rc}"
run env PYTHONPATH="${ORI_DIR}" "${PY}" -m utils_local.jepa_score.analyze floor --run "${B1_OUT}" --out "${RES_DIR}/B2_floor" \
    || echo "[B2] floor 진단 건너뜀"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
P="${RES_DIR}/B2_pairs.json"
pairs=$("${PY}" -c "import json,sys;r=json.load(open(sys.argv[1]));print(f\"짝 {r['n_pairs']} 개 타당>위반 {r['n_pos']} (평균 diff {r['mean_diff']}, 짝 독립 부호 p {r['sign_p']}, Wilcoxon p {r['wilcoxon_p']}; scene {r.get('n_scenes')} 단위 부호 p {r.get('scene_sign_p')})\")" "$P") \
  || die "B2_pairs.json 읽기 실패"
v=$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))['verdict'])" "$J") || die "B2_detail.json 읽기 실패"
summ=$("${PY}" -c "import json,sys;print(json.load(open(sys.argv[1]))['summary'])" "$J") || die "B2_detail.json 읽기 실패"
[[ "${v}" == 예 || "${v}" == 아니오 || "${v}" == "판단 불가" ]] || die "B2_detail.json 판정이 이상함: ${v}"
finish "${v}" "$(cat "$J")" "${summ} | 보조: ${pairs}" \
       "$J" "${RES_DIR}/B2_pairs.csv" "${RES_DIR}/B2_pairs.png" "${RES_DIR}/B2_floor"
fingerprint > "${FP}.tmp" && mv "${FP}.tmp" "${FP}"   # 다음 실행의 건너뛰기 판단 (판정을 쓴 뒤)
exit "${rc}"   # 6 = complete quartet 0 개 (판단 불가; 짝 표·그림은 나옴)
