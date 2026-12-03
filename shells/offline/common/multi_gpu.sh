#!/bin/bash
# =====================================================================================================
#  여러 GPU 에 shard 하나씩 (2026-11-27; 폐쇄망 H100 80GB × 4). source 만 함 (실행 안 함; 함수만 정의, 부작용 없음).
#  python 쪽 = utils_local/common/shard.py (--shard_id/--num_shards 기본값 = env SHARD_ID/NUM_SHARDS, 항목 k → shard k % n, merge·tqdm).
#
#  run_sharded <명령…>
#    GPUS (쉼표, 기본 0,1,2,3) 의 i 번째 GPU 마다 명령 하나를 뒤에서 돌림: CUDA_VISIBLE_DEVICES=<그 GPU> SHARD_ID=<i> NUM_SHARDS=<n> export,
#    인자 안의 {i}·{n}·{gpu} 는 shard 번호·shard 수·GPU 번호로 바꿈 (env 를 읽지 않는 명령용).
#    log = ${SHARD_LOG_DIR:-${RECORD_DIR}/log}/shard_<i>.log — 둘 중 하나는 꼭 (결과 폴더의 record/ 아래; 없으면 rc 2). 이어 쓰기 (>>).
#    모두 기다린 뒤 shard 마다 한 줄 (rc, 마지막 tqdm done/total) 을 출력. 반환: 모두 0 이면 0, 실패한 shard 가 있으면 그 이름을 적고 첫 실패의 rc
#    (다른 shard 는 끝까지 돌림: 끝난 항목은 각 명령이 이어 하기로 남김). 신호 (INT·TERM) 를 받으면 더 띄우지 않고, 띄운 shard 전부
#    (process group 째) TERM → 기다림 → 130. 부모 bash 가 KILL 로 죽어도: 감시 process 가 shard process group 전부에 TERM
#    (+ setpriv --pdeathsig 가 있으면 shard 의 첫 process 도 바로 TERM). 호출한 쪽이 set -e 여도 끝까지 모아 보고.
#    GPU_LOCK_FMT=<경로, {gpu} 포함> 이면 shard 마다 flock 을 잡고 돎 (같은 GPU 를 쓰는 다른 작업과 겹치지 않게). DRY_RUN=1 이면 명령만 출력.
#  예:
#    source shells/offline/common/multi_gpu.sh
#    GPUS=0,1,2,3 RECORD_DIR=<…/record> run_sharded "${PY}" -m utils_local.jepa_score.measure … --out <vjs>      # measure 는 env 로 shard
#    "${PY}" -m utils_local.common.shard merge_jsonl …   # 또는 각 도구의 merge (완결성 확인)
# =====================================================================================================
_ms_kill_all() {   # 띄운 shard 의 process group 전부에 TERM
  local p
  for p in "${_MS_PIDS[@]}"; do kill -TERM -- "-${p}" 2> /dev/null || kill -TERM "${p}" 2> /dev/null || true; done
}
_ms_on_signal() { _MS_SIG=1; echo "[multi_gpu] 신호 → shard ${#_MS_PIDS[@]} 개에 TERM (같은 명령으로 이어서)" >&2; _ms_kill_all; }
_ms_progress() {   # _ms_progress <log> <시작 byte>: 이번 실행에서 덧붙은 부분의 마지막 tqdm done/total (없으면 -)
  local x; x="$(tail -c "+$(( ${2:-0} + 1 ))" "$1" 2> /dev/null | tr '\r' '\n' | grep -oE '[0-9]+/[0-9]+ \[' | tail -1 || true)"; x="${x% [}"; echo "${x:--}"
}
_ms_watch() {   # _ms_watch <pid 파일> <감시 pid…>: 감시 pid 중 하나라도 (KILL 등으로) 없어지면 pid 파일의 shard process group 전부에 TERM
  local pf="$1" p alive; shift
  while :; do
    alive=1; for p in "$@"; do kill -0 "${p}" 2> /dev/null || alive=0; done
    (( alive )) || break
    [[ -f "${pf}" ]] || exit 0                       # 정상 끝 (부모가 pid 파일을 지움)
    sleep 1
  done
  [[ -f "${pf}" ]] && while read -r p; do kill -TERM -- "-${p}" 2> /dev/null || true; done < "${pf}"
  rm -f "${pf}"
}
run_sharded() {
  [[ $# -gt 0 ]] || { echo "[multi_gpu] 사용: run_sharded <명령…>" >&2; return 2; }
  local gs="${GPUS:-0,1,2,3}" logd n i g x rc first=0 lk old_int old_term had_m=0 me="${BASHPID}" wpid="" pf
  local -a gpus args cmd fail=() pd=() rcs=() off=()
  IFS=',' read -r -a gpus <<< "${gs}"; n=${#gpus[@]}
  if (( n == 0 )); then echo "[multi_gpu] GPUS 가 비었음" >&2; return 2; fi
  for g in "${gpus[@]}"; do [[ "${g}" =~ ^[0-9]+$ ]] || { echo "[multi_gpu] GPUS 는 쉼표로 GPU 번호: '${gs}'" >&2; return 2; }; done
  if [[ "$(printf '%s\n' "${gpus[@]}" | sort -u | wc -l)" != "${n}" ]]; then echo "[multi_gpu] GPUS 에 같은 번호가 둘: '${gs}'" >&2; return 2; fi
  logd="${SHARD_LOG_DIR:-${RECORD_DIR:+${RECORD_DIR}/log}}"
  [[ -n "${logd}" ]] || { echo "[multi_gpu] SHARD_LOG_DIR 또는 RECORD_DIR (결과 폴더의 record/) 를 주세요 — log 자리" >&2; return 2; }
  if [[ "${DRY_RUN:-0}" != 1 ]]; then mkdir -p "${logd}" || return 2; fi
  if command -v setpriv > /dev/null && setpriv --help 2>&1 | grep -q -- --pdeathsig; then pd=(setpriv --pdeathsig TERM --); fi
  _MS_PIDS=(); _MS_SIG=0
  old_int="$(trap -p INT)"; old_term="$(trap -p TERM)"
  trap _ms_on_signal INT TERM
  [[ $- == *m* ]] && had_m=1
  if [[ "${DRY_RUN:-0}" != 1 ]]; then
    set -m   # job control: shard 마다 자기 process group (pgid = pid) → kill -- -pid 로 그 아래 전부
    pf="${logd}/.shard_pids.${me}"; : > "${pf}"
    # 감시 process 를 먼저 (shard 를 띄우는 중에 부모가 죽어도): 이 shell (BASHPID) 과 맨 위 shell ($$, 파이프 안에서 불린 경우) 을 봄
    _ms_watch "${pf}" "${me}" "$$" < /dev/null > /dev/null 2>&1 & wpid=$!
  fi
  for (( i = 0; i < n; i++ )); do
    if (( _MS_SIG )); then break; fi               # 띄우는 중에 신호: 나머지는 띄우지 않음
    g="${gpus[i]}"; args=()
    for x in "$@"; do x="${x//\{i\}/${i}}"; x="${x//\{n\}/${n}}"; args+=("${x//\{gpu\}/${g}}"); done
    cmd=("${args[@]}")
    if [[ -n "${GPU_LOCK_FMT:-}" ]]; then lk="${GPU_LOCK_FMT//\{gpu\}/${g}}"; cmd=(flock --no-fork "${lk}" "${cmd[@]}"); fi
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      printf '+ [shard %s/%s gpu %s] CUDA_VISIBLE_DEVICES=%s SHARD_ID=%s NUM_SHARDS=%s' "${i}" "${n}" "${g}" "${g}" "${i}" "${n}"; printf ' %q' "${cmd[@]}"; printf ' >> %q\n' "${logd}/shard_${i}.log"
      continue
    fi
    if [[ -n "${GPU_LOCK_FMT:-}" ]]; then mkdir -p "$(dirname "${lk}")"; fi
    off[i]=$(stat -c %s "${logd}/shard_${i}.log" 2> /dev/null || echo 0)
    CUDA_VISIBLE_DEVICES="${g}" SHARD_ID="${i}" NUM_SHARDS="${n}" NUM_GPUS=1 "${pd[@]}" "${cmd[@]}" < /dev/null >> "${logd}/shard_${i}.log" 2>&1 &
    _MS_PIDS[i]=$!; echo "$!" >> "${pf}"
    echo "[multi_gpu] shard ${i}/${n} gpu ${g} pid $! → ${logd}/shard_${i}.log"
  done
  if [[ "${DRY_RUN:-0}" == 1 ]]; then eval "${old_int:-trap - INT}"; eval "${old_term:-trap - TERM}"; return 0; fi
  if (( _MS_SIG )); then _ms_kill_all; fi
  for i in "${!_MS_PIDS[@]}"; do
    rc=0; wait "${_MS_PIDS[i]}" || rc=$?
    while kill -0 "${_MS_PIDS[i]}" 2> /dev/null; do rc=0; wait "${_MS_PIDS[i]}" || rc=$?; done   # 신호로 wait 가 먼저 풀린 경우 끝날 때까지
    rcs[i]=${rc}
  done
  rm -f "${pf}"; if [[ -n "${wpid}" ]]; then kill "${wpid}" 2> /dev/null || true; wait "${wpid}" 2> /dev/null || true; fi
  eval "${old_int:-trap - INT}"; eval "${old_term:-trap - TERM}"; if (( ! had_m )); then set +m; fi
  for (( i = 0; i < n; i++ )); do
    if [[ -z "${rcs[i]+x}" ]]; then echo "[multi_gpu] shard ${i}/${n} gpu ${gpus[i]} 띄우지 않음 (신호)"; continue; fi
    echo "[multi_gpu] shard ${i}/${n} gpu ${gpus[i]} rc=${rcs[i]} done/total=$(_ms_progress "${logd}/shard_${i}.log" "${off[i]:-0}") log=${logd}/shard_${i}.log"
    if (( rcs[i] != 0 )); then
      fail+=("shard ${i} (gpu ${gpus[i]}, rc ${rcs[i]})")
      if (( first == 0 )); then first=${rcs[i]}; fi
    fi
  done
  _MS_PIDS=()
  if (( _MS_SIG )); then echo "[multi_gpu] 신호로 멈춤 (같은 명령으로 이어서)" >&2; return 130; fi
  if (( ${#fail[@]} )); then echo "[multi_gpu] 실패: ${fail[*]}" >&2; return "${first}"; fi
  return 0
}
