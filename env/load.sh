#!/bin/bash
# =====================================================================================================
# env: ddiff tar → image (오프라인 서버, base image 가 같은 ID 로 이미 있어야 함) → tag ${TAG} → docker run 예
#   Run:     bash env/load.sh                (DDIFF_BIN=<ddiff 실행 파일>, 기본 PATH 의 ddiff)
#   Dry-run: DRY_RUN=1 bash env/load.sh
#   값은 env/IMAGE.json: tag (이 폴더의 image 이름), ddiff_tag (tar 가 복원하는 이름), base, python, ddiff_tar
# =====================================================================================================
set -o pipefail
ENVD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; ROOT="$(dirname "${ENVD}")"
j() { python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],""))' "${ENVD}/IMAGE.json" "$1"; }
TAG="${TAG:-$(j tag)}"; DTAG="$(j ddiff_tag)"; DTAG="${DTAG:-${TAG}}"; BASE="$(j base)"; IPY="$(j python)"
TAR="${TAR:-${ENVD}/ddiff/$(j ddiff_tar)}"; DDIFF_BIN="${DDIFF_BIN:-ddiff}"; DRY_RUN="${DRY_RUN:-0}"
run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] || "$@"; }
echo "[load] base=${BASE} tar=${TAR} → ${DTAG} → tag ${TAG}"
[[ "${DRY_RUN}" == 1 ]] || docker image inspect "${BASE}" > /dev/null 2>&1 || { echo "Error: base image ${BASE} 없음 (두 서버의 base image ID 가 같아야 함)" >&2; exit 3; }
if [[ "${DRY_RUN}" != 1 ]]; then   # .sha256 안의 경로는 만든 서버의 것일 수 있어 첫 칸만 비교
    have="$(sha256sum "${TAR}" | cut -d' ' -f1)"; want="$(cut -d' ' -f1 "${TAR}.sha256")"
    [[ "${have}" == "${want}" ]] || { echo "Error: sha256 다름 ${have} ≠ ${want}" >&2; exit 4; }
    echo "[load] sha256 OK ${have}"
fi
run "${DDIFF_BIN}" load "${TAR}" || exit 1
[[ "${DTAG}" == "${TAG}" ]] || run docker tag "${DTAG}" "${TAG}" || exit 1
cat <<EOF
[Done] image ${TAG}. 실행 예 (ROOT 를 /workspace/root 에, GPU 전부):
  docker run --rm -it --user 0:0 -e HOME=/root --gpus all --shm-size 64g -v ${ROOT}:/workspace/root -w /workspace/root ${TAG} bash
  # container 안: export B_PYTHON=${IPY}; bash shells/others/check/smoke.sh
EOF
