#!/bin/bash
# =====================================================================================================
# Check: 실행 image 안에서 pytest (+ smoke) — image 가 있을 때만 (없으면 exit 3, 만들지·받지 않음)
#   Run:     bash shells/others/check/image_smoke.sh          (IMAGE=<tag>, 기본 env/IMAGE.json 의 tag; IMAGE_PY=<image 안 python>)
#   하는 것: docker run --rm (GPU 없이) -v ROOT:/workspace/root -w /workspace/root <image> <python> -m pytest -q utils_local/check/tests
#   Dry-run: DRY_RUN=1 bash shells/others/check/image_smoke.sh
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh"
cd "${ROOT}" || exit 1
IMAGE="${IMAGE:-$(python3 -c 'import json;print(json.load(open("env/IMAGE.json"))["tag"])' 2>/dev/null)}"
IMAGE_PY="${IMAGE_PY:-$(python3 -c 'import json;print(json.load(open("env/IMAGE.json"))["python"])' 2>/dev/null)}"
[[ -n "${IMAGE}" && -n "${IMAGE_PY}" ]] || { echo "Error: env/IMAGE.json 에 tag·python 이 없음 (IMAGE=, IMAGE_PY= 로 주기)" >&2; exit 2; }
if [[ "${DRY_RUN}" != 1 ]] && ! docker image inspect "${IMAGE}" > /dev/null 2>&1; then
    echo "[image_smoke] image ${IMAGE} 없음 → 건너뜀 (bash env/load.sh 로 ddiff tar 를 load 한 뒤 다시)"; exit 3
fi
run_cmd docker run --rm -e PYTHONDONTWRITEBYTECODE=1 -e HOME=/tmp -e CUDA_VISIBLE_DEVICES= -v "${ROOT}:/workspace/root" -w /workspace/root \
    "${IMAGE}" "${IMAGE_PY}" -m pytest -q -p no:cacheprovider ${TESTS:-utils_local/check/tests}
rc=$?; echo "[Done] image_smoke ${IMAGE} exit ${rc}"; exit ${rc}
