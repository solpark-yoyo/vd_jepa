#!/bin/bash
# =====================================================================================================
# Check: PhyGenBench 평가 가중치 자리 옮기기 (사용자 지시 2026-11-18) — evaluator/phygenbench → evaluator/phyeval/phygenbench
#   같은 파일시스템 안의 rename 한 번이라 내용은 복사·삭제하지 않음. vd_pgml 쪽 hf_hub symlink 8 개도 새 자리로 다시 건다.
#   Run:     bash shells/others/check/move_phygenbench_ckpt_261118.sh     (여러 번 돌려도 안전: 이미 옮겼으면 symlink 만 확인)
#   Dry-run: DRY_RUN=1 …  (할 일만 출력, 아무것도 바꾸지 않음)
#   기록:    research_log/physical_aware/move_phygenbench_phyeval_261118.tsv
# =====================================================================================================
set -u -o pipefail
export PATH=/usr/local/bin:/usr/bin:/bin:${PATH}
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
DRY_RUN="${DRY_RUN:-0}"
E_DIR="${ROOT}/ckpt/original_ckpt/evaluator"; SRC="${E_DIR}/phygenbench"; DST="${E_DIR}/phyeval/phygenbench"
PGML_HF="${PGML_HF:-$(dirname "${ROOT}")/../vd_pgml/ori_vd_pgml_0/ckpt/original_ckpt/hf_hub}"
REC="${ROOT}/research_log/physical_aware/move_phygenbench_phyeval_261118.tsv"
note() { echo "[move] $*"; [[ "${DRY_RUN}" == 1 ]] || printf '%s\t%s\n' "$(date '+%F %T')" "$*" >> "${REC}"; }
# 실제 평가 process 만 찾음 (리뷰 명령의 파일 목록은 제외)
if ps -eo args | grep -E '^[^ ]*python[^ ]* .*(phygenbench_eval|physical_aware_eval)|^(/bin/)?bash [^ ]*run_B19\.sh' > /dev/null; then echo "[move] 멈춤: 이 가중치를 쓰는 평가가 돌고 있음" >&2; exit 3; fi
if [[ -e "${SRC}" && -e "${DST}" ]]; then echo "[move] 멈춤: 옛 자리와 새 자리가 모두 있음 (${SRC}, ${DST})" >&2; exit 2; fi
if [[ -e "${SRC}" ]]; then
  [[ "$(stat -c %d "${SRC}")" == "$(stat -c %d "${E_DIR}/phyeval")" ]] || { echo "[move] 멈춤: 파일시스템이 달라 rename 이 안 됨" >&2; exit 2; }
  note "mv ${SRC#"${ROOT}"/} → ${DST#"${ROOT}"/}"
  [[ "${DRY_RUN}" == 1 ]] || mv -T "${SRC}" "${DST}" || exit 1
elif [[ -e "${DST}" ]]; then echo "[move] 이미 옮겨짐: ${DST#"${ROOT}"/}"
else echo "[move] 멈춤: 옛 자리·새 자리 모두 없음" >&2; exit 2; fi
n=0
for l in "${PGML_HF}"/models--*; do
  [[ -L "${l}" ]] || continue
  old="$(readlink "${l}")"; [[ "${old}" == *"/evaluator/phygenbench/"* ]] || continue
  new="${old/\/evaluator\/phygenbench\//\/evaluator\/phyeval\/phygenbench\/}"
  note "symlink $(basename "${l}") → ${new#"${ROOT}"/}"; n=$((n + 1))
  [[ "${DRY_RUN}" == 1 ]] && continue
  [[ -e "${new}" ]] || { echo "[move] 오류: 새 대상 없음 ${new}" >&2; exit 1; }
  ln -sfn "${new}" "${l}.tmp.$$" && mv -T "${l}.tmp.$$" "${l}" || exit 1
done
echo "[move] symlink ${n} 개 처리"
if [[ "${DRY_RUN}" != 1 ]]; then
  bad=0; for l in "${PGML_HF}"/models--*; do [[ -L "${l}" && ! -e "${l}" ]] && { echo "[move] 끊어진 symlink: ${l}" >&2; bad=1; }; done
  (( bad == 0 )) || exit 1
fi
echo "[Done] move_phygenbench_ckpt (DRY_RUN=${DRY_RUN})"
