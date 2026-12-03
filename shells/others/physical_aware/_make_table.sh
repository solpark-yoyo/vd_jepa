#!/bin/bash
# ===================================================================
#  본 비교 표 (main_results make_table_<model>.sh 의 공통 몸통, owner 2026-11-18). CPU 만, GPU·학습·생성 없음.
#  make_table_<model>.sh 가 TBL_CKPT·TBL_RES (기본 HxWxT)·TBL_SET (기본 prompt 묶음) 을 정하고 source.
#  값 (환경변수): SETTING (통째로) 또는 EVAL_SET EVAL_SEED H W T (→ wd_setting), ROWS (method 또는 method/<k=v>/… 상대 경로, 쉼표; 비우면 전부),
#                 REFERENCE (VideoPhy reference.csv; 범주), DRY_RUN=1 (찾은 행만 출력, 아무것도 안 씀)
#                 TBL_TAG (표 폴더 main/<tag>/; ROWS 로 고른 계열·baseline 표가 전체 표를 덮지 않게)
#  출력: workdir/<mode>/<exp>/<ckpt>/_tables/physical_aware/videophy/<setting>/main/main_table.{csv,md,json} + main_table_rows.tsv
#        (행 = workdir/<mode>/<exp>/<ckpt>/<method>/… 중 eval/physical_aware/videophy/<N>/ 이 있는 method 폴더; 평가 조건이 다르면 멈춤)
#  python 은 export 된 WD_MODE·WD_EXP 로 같은 뿌리를 읽음 (shells/others/_paths.sh).
#  표 = utils_local/physical_aware/b14_report.py main_table (VideoREPA 4 열 + 범주별, 0–1)
# ===================================================================
set -o pipefail
_MT_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
source "${_MT_ROOT}/others/_common.sh"
source "${ROOT}/shells/others/_paths.sh"
# 상대 경로로 실행 (bash shells/offline/…) 하면 _paths.sh 의 $0 판정이 online 이 됨 → 실제 자리로 다시 정함 (절대 경로 실행의 WD_MODE 는 그대로 둠)
if [[ "$0" != */shells/offline/* && "$(realpath "$0" 2> /dev/null)" == */shells/offline/* ]]; then export WD_MODE=offline; fi
cd "${ROOT}" || exit 1
PY="${B_PYTHON:-${PY}}"; DRY_RUN="${DRY_RUN:-0}"
CK="${TBL_CKPT:?TBL_CKPT 가 없음}"
if [[ -z "${SETTING:-}" ]]; then
  _mid="${TBL_RES#*x}"
  SETTING="$(wd_setting "${EVAL_SET:-${TBL_SET:?}}" "${EVAL_SEED:-42}" 1 "${GEN_H:-${H:-${TBL_RES%%x*}}}x${GEN_W:-${W:-${_mid%%x*}}}x${GEN_T:-${T:-${TBL_RES##*x}}}")" || exit 2
fi
_wd_name setting "${SETTING}" || exit 2
# 벤치마크마다 자기 prompt 로 만든 영상의 setting (같은 생성 크기)
_st="${SETTING%_s[0-9]*}"; [[ "${SETTING}" =~ _s[0-9]+$ ]] || _st="${SETTING}"; _res="${_st##*_}"; _sd="${SETTING#*_seed}"; _sd="${_sd%%_*}"; read -r _n2 _ng <<< "$(wd_bench_n "${SETTING%%_seed*}")"; _n2="${BENCH_N2:-${_n2}}"; _ng="${BENCH_NG:-${_ng}}"
VP2_SETTING="$(wd_setting "vp2_${_n2}" "${_sd}" 1 "${_res}")" || exit 2; PGB_SETTING="$(wd_setting "pgb${_ng}" "${_sd}" 1 "${_res}")" || exit 2
REF="${REFERENCE:-${ROOT}/utils_local/third_party/VideoREPA/evaluation/videophy/reference.csv}"
TD="$(wd_table "${CK}" videophy "${SETTING}" main ${TBL_TAG:+"${TBL_TAG}"})" || exit 2   # TBL_TAG (예 vjs_vs_videorepa): 계열·baseline 별 표는 main/<tag>/ 에 (전체 표 main/ 을 덮지 않음, 2026-11-20)
echo "[make_table ${CK}] setting ${SETTING} | rows ${ROWS:-전부} | → ${TD#"${ROOT}"/}/main_table.*"
[[ -f "${REF}" ]] || { echo "[make_table] reference.csv 없음: ${REF}" >&2; exit 3; }
env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}" -m utils_local.physical_aware.b14_report main_table --root "${ROOT}" --ckpt "${CK}" \
    --setting "${SETTING}" --vp2_setting "${VP2_SETTING}" --pgb_setting "${PGB_SETTING}" --reference "${REF}" --rows "${ROWS:-}" --out "${TD}/main_table" --dry_run "$([[ "${DRY_RUN}" == 1 ]] && echo 1 || echo 0)"
rc=$?
[[ "${DRY_RUN}" == 1 ]] && echo "[make_table ${CK}] DRY_RUN: 표 안 씀 (rc ${rc})"
exit "${rc}"
