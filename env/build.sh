#!/bin/bash
# =====================================================================================================
# env: Dockerfile → image ${TAG} → ddiff tar (base 대비 바뀐 layer 만) → env/ddiff/   (바깥망 서버에서, 사람이 실행)
#   Run:     bash env/build.sh               (TAG=…, DDIFF_BIN=<DockerDiff 의 ddiff>, DDIFF_PORT=5000)
#   Dry-run: DRY_RUN=1 bash env/build.sh
#   순서:    [PREPARE (있으면 env/prepare_context.sh ROOT)] → docker build -t ${TAG} env/ → ddiff diff ${BASE} ${TAG} → env/ddiff/<tar> + .sha256
#   ddiff 는 local registry (registry:2.8.3, :${DDIFF_PORT}) 가 필요하다: 없으면 `ddiff server` 로 띄운다.
#   base image ID 가 오프라인 서버와 같아야 load 된다 (env/README.md).
# =====================================================================================================
set -o pipefail
ENVD="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; ROOT="$(dirname "${ENVD}")"
j() { python3 -c 'import json,sys;print(json.load(open(sys.argv[1])).get(sys.argv[2],""))' "${ENVD}/IMAGE.json" "$1"; }
TAG="${TAG:-$(j tag)}"; BASE="$(j base)"; DDIFF_BIN="${DDIFF_BIN:-ddiff}"; DRY_RUN="${DRY_RUN:-0}"
run() { echo "+ $*"; [[ "${DRY_RUN}" == 1 ]] || "$@"; }
echo "[build] base=${BASE} tag=${TAG} context=${ENVD}"
if [[ -f "${ENVD}/prepare_context.sh" ]]; then run bash "${ENVD}/prepare_context.sh" "${ROOT}" || exit 1; fi
run docker build -t "${TAG}" "${ENVD}" || exit 1
mkdir -p "${ENVD}/ddiff"
run bash -c "cd '${ENVD}/ddiff' && '${DDIFF_BIN}' diff '${BASE}' '${TAG}'" || exit 1
made="${ENVD}/ddiff/$(echo "${TAG}" | sed 's#/#--#g; s#:#-#g').tar.gz"
want="${ENVD}/ddiff/$(echo "${TAG}" | tr ':' '-').ddiff.tar.gz"
[[ "${DRY_RUN}" == 1 ]] || { [[ -f "${made}" ]] && mv -f "${made}" "${want}"; (cd "${ENVD}/ddiff" && sha256sum "$(basename "${want}")" > "$(basename "${want}").sha256"); }
echo "[Done] ${want} (+ .sha256). env/IMAGE.json 의 ddiff_tar 를 이 이름으로 바꾸고, HF 올리기는 따로 (사용자 확인 뒤)"
