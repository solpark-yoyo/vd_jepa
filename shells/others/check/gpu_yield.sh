#!/bin/bash
# =====================================================================================================
# Check: GPU 양보 대기 (사용자 규칙 2026-11-18 "b") — "남의" GPU process 를 마지막으로 본 때부터 IDLE_MIN 분이 지났으면 return 0.
#   우리 것 = 작업 폴더 (cwd) 가 OURS_RE 에 맞는 process (주제 A vd_pgml · 주제 B vd_jepa). 우리 것끼리는 기다리지 않음
#   (같은 사용자의 주제 A·B), 순서는 호출한 쪽이 flock ~/tmp/gpu4090.lock 으로 지킴. 남의 process 는 절대 건드리지 않음.
#   마지막으로 본 시각 = LAST_FILE (기본 ~/tmp/gpu_foreign_last_seen, epoch 초) — 여러 실행이 같이 씀. 없으면 지금 본 것으로 침 (안전 쪽).
#   nvidia-smi 실패나 cwd 를 못 읽는 process 는 "남의 것" 으로 봄 (안전 쪽).
#   Run:  source shells/others/check/gpu_yield.sh && gpu_yield      (IDLE_MIN=30, POLL=60, OURS_RE, LAST_FILE 로 바꿈)
#   Test: DRY_RUN=1 이면 지금 상태만 한 번 출력하고 return 0
# =====================================================================================================
gpu_yield() {
  local idle_min="${IDLE_MIN:-30}" poll="${POLL:-60}" re="${OURS_RE:-^/home/geonsoo/Desktop/Datasets/Parksol/vd_(jepa|pgml)/}"
  local last_file="${LAST_FILE:-$HOME/tmp/gpu_foreign_last_seen}" q p cwd foreign now last
  mkdir -p "$(dirname "${last_file}")"
  while :; do
    foreign=0; now=$(date +%s)
    if q=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader 2>/dev/null); then
      for p in $q; do
        cwd=$(readlink -f "/proc/${p}/cwd" 2>/dev/null) || cwd=""
        if [[ -n "${cwd}" && "${cwd}/" =~ ${re} ]]; then :; else
          foreign=$((foreign + 1))
          echo "$(date '+%F %T') pid ${p} cwd=${cwd:-?} $(ps -o user=,args= -p "${p}" 2>/dev/null | cut -c1-200)" >> "${last_file}.log" 2>/dev/null
        fi
      done
    else
      foreign=99
    fi
    (( foreign > 0 )) && { echo "${now}" > "${last_file}.tmp.$$" && mv "${last_file}.tmp.$$" "${last_file}"; }
    last=$(cat "${last_file}" 2>/dev/null || echo "${now}")
    if [[ "${DRY_RUN:-0}" == 1 ]]; then
      echo "[gpu_yield] 남의 GPU process ${foreign} 개, 마지막으로 본 지 $(( (now - last) / 60 )) 분 (DRY_RUN: 기다리지 않음)"; return 0
    fi
    # 우리 것 (주제 A) 이 lock 없이 GPU 를 쓰는 중이면 메모리가 겹치므로 그 process 가 끝날 때까지는 기다림 (30 분 대기는 없음)
    (( now - last >= idle_min * 60 )) && [[ -z "$(printf '%s' "$q" | tr -d '[:space:]')" ]] && { echo "[gpu_yield] 남의 GPU process 를 마지막으로 본 지 $(( (now - last) / 60 )) 분 ≥ ${idle_min} → 진행 $(date '+%F %T')"; return 0; }
    sleep "${poll}"
  done
}
