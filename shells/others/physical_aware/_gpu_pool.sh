#!/bin/bash
# =====================================================================================================
#  offline 서버의 GPU 여러 장에 method 를 하나씩 나눠 돌리는 공통 부분 (H100 80 GB × 4, 사용자 2026-11-18). 학습 하나는 GPU 한 장.
#  쓰는 쪽: pool_job <method> 함수를 정의 → pool_init <ckpt 폴더 이름> → pool_phase <method …> (묶음 안은 동시에, 묶음 사이는 차례로) → pool_finish
#  GPUS="0 1 2 3" (기본) 으로 쓸 GPU 를 고름. method 마다 log = $(wd_run <ckpt> pool)/<method>.log (workdir/<mode>/<exp>/<ckpt>/_runs/physical_aware/pool). DRY_RUN=1 이면 차례로 명령만 출력.
#  끊기면 같은 명령 (끝난 단계는 각 shell 이 건너뜀).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../others/_runtime_env.sh"
# 이 파일은 offline shell 만 씀. 상대 경로로 실행 (bash shells/offline/…) 하면 _paths.sh 의 $0 판정이 online 이 됨 → 실제 자리로 다시 정함 (자식 shell·python 도 받도록 export)
if [[ "$0" != */shells/offline/* && "$(realpath "$0" 2> /dev/null)" == */shells/offline/* ]]; then export WD_MODE=offline; fi
pool_kill() { local c; for c in $(pgrep -P "$1"); do pool_kill "${c}"; kill -TERM "${c}" 2> /dev/null; done; }   # 학습 process 까지 모두 끊음
pool_init() {
  declare -F wd_run > /dev/null || source "${ROOT:?}/shells/others/_paths.sh"
  POOL_LOG="$(wd_run "$1" pool)" || exit 2; read -r -a POOL_GPUS <<< "${GPUS:-0 1 2 3}"; POOL_FAILED=()
  (( ${#POOL_GPUS[@]} > 0 )) || { echo "[pool] GPUS 가 비었음" >&2; exit 2; }
  [[ "${DRY_RUN:-0}" == 1 ]] && return 0
  mkdir -p "${POOL_LOG}" "${TMPDIR:-${HOME}/tmp}"; POOL_DIR="$(mktemp -d -p "${TMPDIR:-${HOME}/tmp}" gpu_pool.XXXX)" || exit 1
  mkfifo "${POOL_DIR}/q" && exec 7<> "${POOL_DIR}/q" || exit 1
  local g; for g in "${POOL_GPUS[@]}"; do echo "${g}" >&7; done
  export GPU_LOCK=""     # GPU 는 pool 이 나눔 (GPU 사이 순서 lock 없음)
  trap 'trap - INT TERM; pool_kill $$; wait; rm -rf "${POOL_DIR}"; echo "[pool] 중단 (같은 명령으로 이어서)"; exit 130' INT TERM
}
pool_phase() {
  local m g; local -a pids=()
  if [[ "${DRY_RUN:-0}" == 1 ]]; then for m in "$@"; do echo "===== ${m}"; pool_job "${m}" || POOL_FAILED+=("${m}"); done; return 0; fi
  for m in "$@"; do
    read -r g <&7
    echo "[pool] ${m} → GPU ${g} (log ${POOL_LOG#"${ROOT}"/}/${m}.log)"
    ( CUDA_VISIBLE_DEVICES="${g}" pool_job "${m}" > "${POOL_LOG}/${m}.log" 2>&1; rc=$?; echo "${m} ${rc}" >> "${POOL_DIR}/rc"; echo "${g}" >&7 ) &
    pids+=($!)
  done
  wait "${pids[@]}"
  local r
  while read -r m r; do
    [[ "${r}" == 130 || "${r}" == 143 ]] && { rm -rf "${POOL_DIR}"; echo "[pool] 중단: ${m} (같은 명령으로 이어서)"; exit 130; }
    [[ "${r}" == 0 ]] || POOL_FAILED+=("${m}")
  done < <(cat "${POOL_DIR}/rc" 2> /dev/null); : > "${POOL_DIR}/rc"
}
pool_finish() { [[ "${DRY_RUN:-0}" == 1 ]] || rm -rf "${POOL_DIR}"; (( ${#POOL_FAILED[@]} == 0 )) || { echo "[pool] 실패: ${POOL_FAILED[*]} (같은 명령으로 다시)"; return 1; }; }
