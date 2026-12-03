# env — 실행 image vd-jepa:h100

자리 (2026-11-27): code ROOT 옆 `vd_jepa/env/` (예전 `ROOT/env/`). 아래 `bash env/…` 는 vd_jepa/ 에서 (ROOT 에서는 `bash ../env/…`); script 가 code ROOT 를 스스로 찾음 (ROOT= 로 덮어씀).

| 항목 | 값 |
|---|---|
| base image | `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214` (오프라인 서버에 **같은 image ID** 로 있어야 ddiff load 가 됨) |
| python · torch | `/ddiff-base/py3.10-torch2.9.0/.venv/bin/python` · torch 2.9.0+cu126 (base CUDA 12.4.1) |
| 더한 것 | `requirements.txt` (av, safetensors, pytest; base 의 torch·numpy·pillow 는 constraints 로 고정), apt openmpi |
| tar | `ddiff/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz` (131,833,250 B) = `ddiff diff <base> aris-ps-run_20261114_jepa:h100` (2026-11-14, 4090, aris 하네스) |
| code 가 import 하는 것 | `requirements_code.txt` (numpy, av, safetensors, pillow, pytest; transformers 불필요) |

- `bash env/load.sh` : sha256 확인 → `ddiff load` (복원 이름 `aris-ps-run_20261114_jepa:h100`) → `docker tag … vd-jepa:h100` → docker run 예 출력.
- `bash env/build.sh` : (바깥망, 사람이) `docker build -t vd-jepa:h100 env/` → `ddiff diff` → `env/ddiff/vd-jepa-h100.ddiff.tar.gz`. ddiff 는 DockerDiff (github.com/junwha/DockerDiff), local registry (`registry:2.8.3`) 필요.
- 확인: `bash shells/others/check/image_smoke.sh` (image 안 pytest), `bash shells/others/check/env_check.sh` (지금 python 대 requirements_code).
