#!/bin/bash
# ===================================================================
#  공통 (shells/ 아래 shell 이 source): ROOT · PY · GPU · DRY_RUN · DETACH
#    ROOT  이 파일 자리에서 위로 올라가 utils_local/ 과 shells/ 가 둘 다 있는 첫 폴더 (폴더 이름은 코드에 적지 않는다; ROOT=… 로 덮어쓸 수 있음)
#    PY    B_PYTHON > image python (/ddiff-base/py3.10-torch2.9.0/.venv/bin/python, /workspace/.venv/bin/python) > 켜 둔 venv > docker 안의 python3 > conda env ${CONDA_ENV:-vd} > python3
#    GPU   GPU=0,1 이면 CUDA_VISIBLE_DEVICES 로
#    DRY_RUN=1  명령만 출력 (run_cmd)
#    DETACH=1   detach_if_requested <이름> <로그>: setsid nohup 으로 같은 shell 을 뒤에서 다시 실행, pid 는 workdir/run.pid 에 한 줄
# ===================================================================
source "$(dirname "${BASH_SOURCE[0]}")/_runtime_env.sh"
find_root() {   # find_root <폴더>: 그 폴더부터 위로, utils_local/ 과 shells/ 가 둘 다 있는 첫 폴더
    local d; d="$(cd -P "$1" 2>/dev/null && pwd)" || return 1
    while [[ -n "${d}" && "${d}" != / ]]; do
        [[ -d "${d}/utils_local" && -d "${d}/shells" ]] && { echo "${d}"; return 0; }
        d="$(dirname "${d}")"
    done
    return 1
}
ROOT="${ROOT:-$(find_root "$(dirname "${BASH_SOURCE[0]}")")}" || { echo "Error: utils_local/ + shells/ 가 있는 ROOT 를 ${BASH_SOURCE[0]} 위에서 못 찾음" >&2; exit 1; }
export ROOT PYTHONUNBUFFERED=1 PYTHONNOUSERSITE=1

pick_python() {   # → python 절대경로 (없으면 빈 값)
    local c base
    if [[ -n "${B_PYTHON:-}" ]]; then command -v "${B_PYTHON}"; return; fi
    for c in /ddiff-base/py3.10-torch2.9.0/.venv/bin/python /workspace/.venv/bin/python "${VIRTUAL_ENV:-/nonexistent}/bin/python"; do [[ -x "${c}" ]] && { echo "${c}"; return; }; done
    if [[ -f /.dockerenv ]] && command -v python3 > /dev/null; then command -v python3; return; fi
    base="${CONDA_ROOT:-$(conda info --base 2>/dev/null)}"; base="${base:-${HOME}/anaconda3}"
    c="${base}/envs/${CONDA_ENV:-vd}/bin/python"; [[ -x "${c}" ]] && { echo "${c}"; return; }
    command -v python3
}
pick_env_python() {   # pick_env_python <지정값> <conda env 이름>: 지정값 > 그 conda env (있을 때) > pick_python (docker 는 image python 하나)
    local c="${CONDA_ROOT:-${HOME}/anaconda3}/envs/$2/bin/python"
    if [[ -n "$1" ]]; then echo "$1"; elif [[ -x "${c}" ]]; then echo "${c}"; else pick_python; fi
}
PY="${PY:-$(pick_python)}"
[[ -n "${GPU:-}" ]] && export CUDA_VISIBLE_DEVICES="${GPU}"
DRY_RUN="${DRY_RUN:-0}"

run_cmd() {   # run_cmd 명령…: 출력하고 (DRY_RUN=1 이면 출력만) 실행
    local x s=""; for x in "$@"; do s+="$(printf '%q' "${x}") "; done; echo "+ ${s% }"
    [[ "${DRY_RUN}" == 1 ]] && return 0; "$@"
}
detach_if_requested() {   # detach_if_requested <이름> <로그> [인자…]: DETACH=1 이면 이 shell 을 setsid nohup 으로 다시 띄우고 exit 0
    [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]] || return 0
    local name="$1" log="$2"; shift 2
    mkdir -p "$(dirname "${log}")" "${ROOT}/workdir"
    DETACH=0 setsid nohup bash "$0" "$@" >> "${log}" 2>&1 < /dev/null &
    echo "$! ${name} $(date '+%F %T') ${log}" >> "${ROOT}/workdir/run.pid"
    echo "[detach] ${name} pid $! → ${log}"; exit 0
}
