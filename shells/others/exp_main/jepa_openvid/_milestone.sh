#!/usr/bin/env bash
# ===================================================================
#  [offline] JEPA-OpenVid milestone 입구 (run_M0–M3.sh 가 부름; 옛 이름 RUN.sh):  bash _milestone.sh <smoke|M0|M1|M2|M3> [--fg] [--force] [이름=값 …]
#  (idea 폴더 맨 위의 RUN.sh 가 이 파일을 부른다. ROOT 에서 손으로 돌릴 때는 run_main.sh 를 직접 쓴다.)
#    smoke  CPU, 전경: pytest (작은 무작위 모델; 데이터·가중치 불필요)
#    M0     GPU sanity: 진짜 가중치를 온라인에서 만든 기준 (configs/ref_*.npz) 과 CPU·GPU 로 대조, 표본 clip 이 전부 읽히는지 (census),
#           앞 clip 의 T = 8·16 시간과 peak VRAM (run_check.sh) → M1–M3 예상 GPU 시간, GPU 시간 상한에 맞춘 clip 수
#    M1     표본 T=16 → major·minor 그림, nuisance, eps 바닥           (계획서 B1·B3;  run_main.sh R104 R105)
#    M2     앞 N_SUB clip × reverse·shuffle·freeze·hflip → paired 분석 (B4;  R201–R205)
#    M3     앞 N_SUB clip × {window=start, T=8} → 순서 일치             (B2;  R301–R303)
#           M2·M3 는 비교할 원본 (T=16, 앞 N_SUB clip; R104 의 앞부분) 이 없으면 그것부터 잰다 (M1 이 쟀으면 건너뜀).
#  M0–M3 는 nohup 백그라운드 (pid → runs.pid, 로그 → logs/<MS>.log 에 이어 씀, 결과 → results/<MS>.json), --fg 면 전경.
#  results/<MS>.json 의 status: running → done | failed | stopped. 끊기면 같은 명령 (끝난 clip 은 건너뜀).
#  clip 별 결과는 workdir/jepa_score/ 에 쓰고, milestone 이 끝날 때 results/workdir/ 에 사본을 둔다 (그림은 results/M1_topk/ 에도).
#  runs.pid 의 pid 를 kill 하면 그 아래 process 까지 같이 끝난다 (kill -9 여도 몇 초 안에 끝낸다). 일은 자기 process group 으로 돌고
#  그 group 전체에 신호를 보내므로, 멈추는 순간 막 시작되던 process 도 남지 않는다.
#  한 번에 milestone 하나: M0–M3 중 하나가 이 폴더에서 돌고 있으면 새로 시작하지 않는다 (exit 4; 같은 container 안에서 시작한 것만 보인다).
#  M1–M3 는 M0 가 통과한 뒤에만 시작한다 (exit 5; results/M0.json 의 gate). --force = 이 확인만 건너뜀.
#  clip 수: 명령줄의 N_MAIN·N_SUB > M0 가 상한 (MAX_GPU_HOURS, 없으면 B_MAX_GPU_HOURS_PER_IDEA, 없으면 48) 에 맞춘 값
#  (results/budget.json: 계획의 N_MAIN : N_SUB 비율 그대로 줄임; M1–M3 가 시작된 뒤에는 M0 를 다시 돌려도 바뀌지 않는다) > 목록 전부·200.
#  그 값이 0 이면 (남은 GPU 시간에 clip 하나도 안 들어감) 시작하지 않는다 (exit 5; --force 로도 건너뛰지 않는다. N_MAIN·N_SUB 를 직접 준다).
#  위치는 환경변수로만: PS_DATA_ROOT ($PS_DATA_ROOT/openvid_jepa_sample 에 clip 과 sample_seed=0.csv),
#  PS_HF_CKPT_DIR 또는 HF cache (가중치 repo_id ParkSol/ori_vd_jepa; ps/ckpt_path.py), B_PYTHON (없으면 python3).
#  GPU 는 받은 CUDA_VISIBLE_DEVICES 그대로 (GPU 하나에 shard 하나). 네트워크·설치 없음.
#  이름=값 예: N_MAIN=500 N_SUB=100, JAC_CHUNK=32, DRY_RUN=1 (명령만 출력). 값의 뜻은 online/_common.sh 와 run_main.sh.
# ===================================================================
set -uo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; ROOT="$(cd "${HERE}/../../.." && pwd -P)"; cd "${ROOT}" || exit 1
MS="${1:?usage: bash RUN.sh <smoke|M0|M1|M2|M3> [--fg] [--force] [NAME=value ...]}"; shift
case "${MS}" in smoke|M0|M1|M2|M3) ;; *) echo "unknown milestone: ${MS}" >&2; exit 2 ;; esac
unset TRANSFORM WINDOW STRIDE TAG OUT_DIR BATCH SHARD_ID NUM_SHARDS RUNS   # run 폴더·clip 범위를 바꾸는 이름은 밖의 환경에서 받지 않는다 (아래 이름=값 인자로 준 것만)
FG=0; INNER=0; FORCE=0
for a in "$@"; do
    case "${a}" in
        --fg) FG=1 ;;
        --force) FORCE=1 ;;
        --inner) INNER=1 ;;
        *=*) [[ "${a%%=*}" =~ ^[A-Za-z_][A-Za-z0-9_]*$ ]] || { echo "unknown option: ${a}" >&2; exit 2; }; export "${a?}" ;;
        *) echo "unknown option: ${a}" >&2; exit 2 ;;
    esac
done
DRY_RUN="${DRY_RUN:-0}"
[[ "${MS}" == smoke ]] && { FG=1; export CUDA_VISIBLE_DEVICES=""; }
[[ "${DRY_RUN}" == 1 ]] && FG=1
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" TRANSFORMERS_OFFLINE=1 PYTHONUNBUFFERED=1 PYTHONDONTWRITEBYTECODE=1
[[ -n "${HOME:-}" && -w "${HOME}" ]] || export HOME=/tmp   # image 안의 사용자는 HOME 이 없다 (matplotlib 등의 cache 자리)
# with_env 이름=값… 명령…: `env` 대신 (환경변수를 주고 명령을 그 process 로 실행). PATH 의 env 가 다른 것일 수 있다:
# H100 base image 는 PATH 맨 앞의 /root/.local/bin/env 가 uv 의 PATH 설정 script 라, `env X=1 bash …` 가 아무것도 돌리지 않고 0 으로 끝난다.
with_env() ( while [[ $# -gt 0 && "$1" =~ ^[A-Za-z_][A-Za-z0-9_]*= ]]; do export "${1?}"; shift; done; exec "$@" )
PY="$(command -v "${B_PYTHON:-python3}" 2> /dev/null || command -v python3)"; [[ -z "${PY}" || "${PY}" == /* ]] || PY="${PWD}/${PY}"
# 절대 경로로 넘긴다: online/_common.sh 는 PATH 앞에 /usr/local/bin:/usr/bin:/bin 을 놓으므로, 이름 (python3) 만 넘기면 다른 python 이 될 수 있다
export PYTHON_BIN="${PY}"
MSD="${MS_DIR:-workdir/exp_main/jepa_openvid/milestones}"   # milestone 결과·로그·pid 자리 (ROOT 기준)
LOG="${MSD}/logs/${MS}.log"; OUT="${MSD}/results/${MS}.json"
[[ "${DRY_RUN}" == 1 ]] && LOG=/dev/null
state() {   # state <status> [pid] : results/<MS>.json 한 줄 (끝나면 results.py 가 전체 결과로 바꿔 쓴다)
    [[ "${DRY_RUN}" == 1 ]] && return 0
    printf '{"milestone": "%s", "status": "%s", "pid": %d, "at": "%s"}\n' "${MS}" "$1" "${2:-$$}" "$(date -u '+%FT%TZ')" > "${OUT}.$$.tmp" \
        && mv -f "${OUT}.$$.tmp" "${OUT}"
}
tree() { local c; for c in $(grep -ls "^PPid:[[:space:]]*$1\$" /proc/[0-9]*/status 2> /dev/null | cut -d/ -f3); do tree "${c}"; done; echo "$1"; }
cmdline() { tr '\0' ' ' < "/proc/$1/cmdline" 2> /dev/null; }
pstat() { sed 's/^.*) //' "/proc/$1/stat" 2> /dev/null; }   # "<state> <ppid> <process group> ..." (이름에 빈칸이 있어도 맞게)
alive() { grep -qsE "\) [^Z] [0-9]+ $1 " /proc/[0-9]*/stat; }   # process group $1 에 아직 도는 process 가 있는가 (zombie 는 세지 않는다)
WORK=""; GROUP=0; WATCH=""; STARTED="${INNER}"   # 백그라운드로 띄운 쪽 (--inner) 은 띄운 shell 이 이미 running 을 써 두었다
end_work() {   # 일 (WORK 와 그 아래 전부) 을 끝낸다. $1 = 1: 이 shell 이 WORK 의 부모라서 끝나기를 기다릴 수 있다
    local i
    if [[ "${GROUP}" == 1 ]]; then   # process group 에 신호 하나: pid 목록과 달리, 그 순간 fork 되던 child 도 빠지지 않는다
        kill -TERM -- "-${WORK}" 2> /dev/null
        [[ "${1:-0}" == 1 ]] && wait "${WORK}" 2> /dev/null
        for i in $(seq 50); do alive "${WORK}" || return 0; sleep 0.1; done   # 측정 python 은 하던 계산 한 번을 마치고 "stopped" 를 적고 나간다
        kill -KILL -- "-${WORK}" 2> /dev/null   # 5 초가 지나도 남은 것 (다시 시작하면 끝난 clip 부터 이어진다)
    else                             # job control 이 없는 bash: /proc 에서 읽은 pid 목록으로
        # shellcheck disable=SC2046
        kill -TERM $(tree "${WORK}") 2> /dev/null
        [[ "${1:-0}" == 1 ]] && wait "${WORK}" 2> /dev/null
    fi
    return 0
}
on_term() {   # kill <pid>: 아래 process 를 모두 끝내고 status 를 stopped 로
    trap '' TERM INT HUP
    [[ -n "${WATCH}" ]] && kill "${WATCH}" 2> /dev/null
    [[ -n "${WORK}" ]] && end_work 1
    [[ "${STARTED}" == 1 ]] && { state stopped; echo "[RUN] ${MS} stopped" >> "${LOG}"; }
    exit 143
}
guard() {   # kill -9 <pid> 면 위의 trap 이 돌지 못한다: 2 초마다 이 RUN.sh 를 보고, 없어졌으면 (zombie 포함) 아래 process 를 끝내고 stopped 로
    [[ -r "/proc/$$/stat" ]] || return 0
    while [[ "$(pstat $$)" == [!Z]* ]]; do sleep 2; done
    [[ "$(cmdline "${WORK}")" == "$(cmdline "${BASHPID}")" ]] && end_work   # 일이 아직 이 RUN.sh 의 것일 때만
    grep -qs '"status": "running"' "${OUT}" && { state stopped; echo "[RUN] ${MS} stopped (RUN.sh itself was killed)" >> "${LOG}"; }
}
[[ "${FG}" == 1 || "${INNER}" == 1 ]] && trap on_term TERM INT HUP
fail() {   # fail <말> : 시작하지 못함 (exit 3). 백그라운드 쪽이면 로그와 status 에도 남긴다
    echo "$1" >&2
    [[ "${STARTED}" == 1 ]] && { mkdir -p "${MSD}/logs" "${MSD}/results"; echo "[RUN] $1" >> "${LOG}"; state failed; }
    exit 3
}
if [[ "${MS}" != smoke ]]; then   # 데이터·가중치 자리 (하네스의 환경변수), GPU, 결과 자리
    [[ -n "${PS_DATA_ROOT:-}" || -n "${DATA_ROOT:-}" || -d datasets/openvid/jepa_sample ]] || fail "PS_DATA_ROOT not set (and no datasets/openvid/jepa_sample)"
    export DATA_NAME="${DATA_NAME:-jepa_sample}" DATA_ROOT="${DATA_ROOT:-${PS_DATA_ROOT:-datasets/openvid}/${PS_DATA_ROOT:+openvid_}jepa_sample}"
    export LIST="${LIST:-${DATA_ROOT}/sample_seed=0.csv}"
    if [[ -z "${MODEL_KEY:-}" ]]; then
        if [[ -f ps/ckpt_path.py ]]; then
            repo="$("${PY}" ps/ckpt_path.py "${CKPT_REPO:-ParkSol/ori_vd_jepa}")" || fail "checkpoint ${CKPT_REPO:-ParkSol/ori_vd_jepa} not found (ps/ckpt_path.py)"
            MODEL_KEY="${repo}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256"
        else MODEL_KEY="ckpt/original_ckpt/vjepa2-vitl-fpc64-256"; fi
    fi
    export MODEL_KEY
    GPUS="${GPUS:-${CUDA_VISIBLE_DEVICES:-0}}"; export GPUS="${GPUS//,/ }"
    export WAIT_IDLE="${WAIT_IDLE:-0}" YIELD_GPU="${YIELD_GPU:-0}" TIMING_CSV="${TIMING_CSV:-${MSD}/results/timing_all.csv}"
fi
running() {   # 이 폴더에서 돌고 있는 milestone 과 그 pid (results/<M>.json 이 running 이고, 그 pid 가 이 폴더에서 도는 RUN.sh <M> 일 때)
    local m p
    for m in M0 M1 M2 M3; do
        p="$(sed -n 's/.*"status": "running", "pid": \([0-9][0-9]*\).*/\1/p' "${MSD}/results/${m}.json" 2> /dev/null | head -n 1)"
        [[ -n "${p}" && "${p}" != "$$" && "$(readlink "/proc/${p}/cwd" 2> /dev/null)" == "${ROOT}" ]] || continue
        cmdline "${p}" | grep -q "_milestone.sh ${m} " && { echo "${m} ${p}"; return 0; }
    done
    return 0
}
budget() { "${PY}" -c 'import json, sys; v = json.load(open(sys.argv[2])).get(sys.argv[1]); print("" if v is None else int(v))' "$1" "${MSD}/results/budget.json" 2> /dev/null; }
if [[ "${MS}" == M[123] ]]; then   # clip 수: 명령줄 > M0 가 GPU 시간 상한에 맞춘 값 (results/budget.json) > 기본. 맞춘 값이 0 이면 시작하지 않는다
    NOFIT=""
    [[ -n "${N_MAIN:-}" ]] || { N_MAIN="$(budget n_main)"; [[ "${MS}" == M1 && "${N_MAIN}" == 0 ]] && NOFIT=N_MAIN; }
    [[ -n "${N_SUB:-}" ]] || { N_SUB="$(budget n_sub)"; [[ "${MS}" != M1 && "${N_SUB}" == 0 ]] && NOFIT=N_SUB; }
    [[ -z "${NOFIT}" ]] || { echo "no clip of ${MS} fits into the GPU hours that are left (results/budget.json: ${NOFIT,,} 0): give ${NOFIT}=<clips> (M0 with a higher MAX_GPU_HOURS makes the numbers again only while no results/M1.json, M2.json or M3.json is there)" >&2; exit 5; }
fi
N_MAIN="${N_MAIN:-0}"; N_SUB="${N_SUB:-200}"; T_MAIN="${T_MAIN:-16}"; T_ALT="${T_ALT:-8}"; CHUNK_ALT="${CHUNK_ALT:-32}"
export N_MAIN N_SUB T_MAIN T_ALT CHUNK_ALT
if [[ "${INNER}" == 0 && "${DRY_RUN}" != 1 && "${MS}" != smoke ]]; then
    read -r m p <<< "$(running)"
    [[ -z "${p}" ]] || { echo "${m} is already running here (pid ${p}), one milestone at a time: wait for it, or kill ${p} and start again" >&2; exit 4; }
    if [[ "${MS}" != M0 && "${FORCE}" != 1 ]]; then
        "${PY}" - "${MSD}" <<'PY' || exit 5
import json, sys
try:
    d = json.load(open(sys.argv[1] + "/results/M0.json"))
except (OSError, ValueError):
    sys.exit("no results/M0.json: run `bash RUN.sh M0` first (--force starts without it)")
g = d.get("gate") or {}
if d.get("status") != "done" or not g.get("pass"):
    sys.exit(f"M0 did not pass (status {d.get('status')}, failed checks {g.get('failed')}): see logs/M0.log, fix and run M0 again "
             "(--force starts anyway)")
PY
    fi
fi
mkdir -p "${MSD}/logs" "${MSD}/results" || exit 1
if [[ "${FG}" == 0 && "${INNER}" == 0 ]]; then
    nohup bash "${HERE}/_milestone.sh" "${MS}" --inner "$@" > /dev/null 2>&1 &
    pid=$!
    state running "${pid}"
    echo "${pid} ${MS} $(date '+%F %T')" >> "${MSD}/runs.pid"
    echo "launched ${MS}  pid=${pid}  log=${LOG}  results=${OUT}"
    exit 0
fi
py() { echo "+ ${PY} $*"; [[ "${DRY_RUN}" == 1 ]] || "${PY}" "$@"; }
body() {
    local rc=0 first="" ref kind dev extra tol
    echo "[RUN] ${MS} $(date '+%F %T') root=${ROOT} python=${PY} CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES-unset} N_MAIN=${N_MAIN} N_SUB=${N_SUB}"
    case "${MS}" in
        smoke)
            if [[ "${DRY_RUN}" == 1 ]]; then py -m pytest -q utils_local/check/tests/jepa_score -p no:cacheprovider; return 0; fi
            py -m pytest -q utils_local/check/tests/jepa_score -p no:cacheprovider 2>&1 | tee "${MSD}/logs/smoke_pytest.txt"
            return "${PIPESTATUS[0]}" ;;
        M0)
            if [[ -f "${LIST}" ]]; then
                first="$("${PY}" -c 'import csv, sys; print(next(csv.DictReader(open(sys.argv[1], newline="")))["video"])' "${LIST}")" || rc=1
            fi
            [[ "${DRY_RUN}" == 1 ]] || rm -f "${MSD}"/results/M0_ref_*.json "${MSD}/results/M0_census.json"
            for kind in made clip0; do   # 온라인 (CPU) 에서 만든 기준과: CPU 로 (코드·가중치·decode 가 같은지), 그리고 GPU 로 (허용 오차 REF_TOL_GPU)
                ref="examples/assets/jepa_openvid/ref_${kind}.npz"; extra=()
                [[ -f "${ref}" ]] || { echo "[RUN] ${ref} 없음: 이 대조는 건너뜀"; continue; }
                [[ "${kind}" == clip0 ]] && extra=(--video "${DATA_ROOT}/${first}")
                for dev in cpu "${DEVICE:-cuda}"; do
                    tol=(); [[ "${dev}" == cpu ]] || tol=(--ref_tol "${REF_TOL_GPU:-1e-2}")
                    py -m utils_local.jepa_score.vjepa2_torch --model_key "${MODEL_KEY}" --device "${dev}" ${extra[@]+"${extra[@]}"} \
                        --ref "${ref}" ${tol[@]+"${tol[@]}"} --json_out "${MSD}/results/M0_ref_${kind}_${dev%%:*}.json" || rc=1
                    [[ "${DEVICE:-cuda}" == cpu ]] && break
                done
            done
            py -m utils_local.jepa_score.videos --data_root "${DATA_ROOT}" --list "${LIST}" --T "${T_MAIN}" --json_out "${MSD}/results/M0_census.json" || rc=1
            with_env SWEEP_T="${SWEEP_T:-${T_ALT} ${T_MAIN}}" CHUNK_T="${CHUNK_T:-${T_MAIN}}" MAIN_T="${MAIN_T:-${T_MAIN}}" \
                SMALL_T="${SMALL_T:-${T_ALT}}" MAIN_BUDGET_MIN="${MAIN_BUDGET_MIN:-10}" \
                bash shells/others/check/run_check.sh || rc=1 ;;
        M1) with_env STEPS="R104 R105" bash "${HERE}/_run_main.sh" || rc=1 ;;
        M2) with_env N_MAIN="${N_SUB}" STEPS="R104 R201 R202 R203 R204 R205" bash "${HERE}/_run_main.sh" || rc=1 ;;   # R104 = 비교할 원본 (앞 N_SUB clip; 있으면 건너뜀)
        M3) with_env N_MAIN="${N_SUB}" STEPS="R104 R301 R302 R303" bash "${HERE}/_run_main.sh" || rc=1 ;;
    esac
    return "${rc}"
}
[[ "${STARTED}" == 1 ]] || { state running; STARTED=1; }
set -m 2> /dev/null   # job control 을 이 한 줄 동안만: 아래 일이 자기 process group 이 된다 (그 안의 shell 은 group 을 더 만들지 않는다)
if [[ "${INNER}" == 1 ]]; then body >> "${LOG}" 2>&1 < /dev/null & else body > >(tee -a "${LOG}") 2>&1 < /dev/null & fi
WORK=$!
set +m 2> /dev/null
[[ "$(pstat "${WORK}" | cut -d' ' -f3)" == "${WORK}" ]] && GROUP=1
[[ "${DRY_RUN}" == 1 || "${MS}" == smoke ]] || { guard > /dev/null 2>&1 < /dev/null & WATCH=$!; }
wait "${WORK}"; rc=$?; WORK=""
[[ -n "${WATCH}" ]] && kill "${WATCH}" 2> /dev/null
[[ "${INNER}" == 1 ]] || sleep 0.2   # 전경: tee 가 마지막 줄을 쓸 틈
[[ "${DRY_RUN}" == 1 ]] && exit "${rc}"
root="workdir/jepa_score/videos=${DATA_NAME:-jepa_sample}/${MODEL:-vjepa2-vitl-fpc64-256}"
if [[ "${MS}" == M1 && -d "${root}/T=${T_MAIN}_fps=${FPS:-4}/topk" ]]; then   # major·minor 그림은 찾기 쉬운 자리에도
    mkdir -p "${MSD}/results/M1_topk" && cp -f "${root}/T=${T_MAIN}_fps=${FPS:-4}/topk/"* "${MSD}/results/M1_topk/" 2> /dev/null
fi
# shellcheck disable=SC2046
"${PY}" -m utils_local.jepa_score.results "${MS}" --out "${OUT}" --exit_code "${rc}" --runs_root "${root}" \
    --T_main "${T_MAIN}" --T_alt "${T_ALT}" --fps "${FPS:-4}" --list "${LIST:-}" --n_main "${N_MAIN}" --n_sub "${N_SUB}" \
    --chunk_alt "${CHUNK_ALT}" --max_gpu_hours "${MAX_GPU_HOURS:-${B_MAX_GPU_HOURS_PER_IDEA:-48}}" --budget "${MSD}/results/budget.json" \
    --pytest_log "${MSD}/logs/smoke_pytest.txt" --parts $(ls "${MSD}"/results/"${MS}"_ref_*.json "${MSD}"/results/"${MS}"_census.json 2> /dev/null) 2>&1 | tee -a "${LOG}"
[[ "${PIPESTATUS[0]}" == 0 ]] || { [[ "${rc}" != 0 ]] || rc=1; }   # 결과 json 을 못 썼다
grep -qs '"status": "running"' "${OUT}" && state failed
exit "${rc}"
