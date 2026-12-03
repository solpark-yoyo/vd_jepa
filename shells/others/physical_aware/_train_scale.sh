#!/bin/bash
# =====================================================================================================
#  offline 학습 규모를 실행 때 자동으로 정함 (사용자 지정 2026-11-18): 그 서버의 OpenVid clip 을 세어 (최대 64,000) 1 epoch, batch 4.
#  train_scale <ckpt 폴더 이름> <학습 frame 수>: 학습 목록 csv 를 만들고 CLIPS·STEPS·BATCH·*_CLIPS_CSV·TRAIN_EXTRA 를 export.
#  OPENVID_ROOT (기본 datasets/openvid) · OPENVID_META · MAX_CLIPS (기본 64000) · TRAIN_BATCH (기본 4) 로 바꿈. TRAIN_SCALE=fixed 면 shell 기본값 그대로.
# =====================================================================================================
declare -F wd_data > /dev/null || source "${ROOT:?}/shells/others/_paths.sh"   # 학습 목록·latent 자리 = wd_data (workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/…)
scale_py() { declare -F pick_python > /dev/null || source "${ROOT:?}/shells/others/_common.sh"; echo "${B_PYTHON:-$(pick_python)}"; }
rw_needed() { local m; for m in "$@"; do case "${m}" in vjs_rw|vjs_rw_temporal|vjs_infonce|vjs_infonce_temporal) return 0;; esac; done; return 1; }   # 학습 clip VJS 측정 (rw 캐시) 을 읽는 method 가 있나
needs_train() { local m; [[ -n "${ONLY:-}" ]] || return 0; for m in ${ONLY}; do case "${m}" in baseline|physvid|videorepa_released|wmreward) ;; *) return 0;; esac; done; return 1; }   # 학습 없는 method 만 고르면 학습 data 준비를 건너뜀
train_scale() {
  [[ "${TRAIN_SCALE:-auto}" == fixed ]] && return 0
  local ck="$1" t="$2" root="${OPENVID_ROOT:-datasets/openvid}" max="${MAX_CLIPS:-64000}" bs="${TRAIN_BATCH:-4}" n csv py="$(scale_py)"
  local -a cmd=(env PYTHONPATH="${ROOT}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES= "${py}" -m utils_local.check.count_openvid --root "${root}" ${OPENVID_META:+--meta "${OPENVID_META}"} --min_frames "${t}" --max_clips "${max}")
  n="$(cd "${ROOT}" && "${cmd[@]}" --count_only 1)" || { echo "[scale] OpenVid clip 을 셀 수 없음 (${root})" >&2; return 1; }
  [[ "${n}" =~ ^[0-9]+$ ]] && (( n >= bs )) || { echo "[scale] 학습 clip 이 ${n} 개뿐 (batch ${bs} 이상 필요)" >&2; return 1; }
  csv="$(dirname "$(wd_data "${ck}" clips x)")/openvid_T${t}_n${n}.csv"
  if [[ "${DRY_RUN:-0}" != 1 ]]; then (cd "${ROOT}" && "${cmd[@]}" --write_csv "${csv}" --path_root "${ROOT}" > /dev/null) || return 1; fi
  export CLIPS="${n}" STEPS="$(( (n + bs - 1) / bs ))" BATCH="${bs}" TRAIN_LIST_CSV="${csv}"
  export B9_CLIPS_CSV="${csv}" B14_CLIPS_CSV="${csv}" B18_CLIPS_CSV="${csv}" B16_CLIPS_CSV="${csv}" CLIPS_CSV="${csv}"
  echo "[scale] ${ck}: OpenVid ${n} clip (T ≥ ${t}, 최대 ${max}) · batch ${bs} · 1 epoch = ${STEPS} step · 목록 ${csv#"${ROOT}"/}"
}
# vjs_infonce* 의 1 epoch step 수: positive clip (negative = 앞 NEG 비율, 올림) 을 step 당 BATCH − NNEG 개씩
infonce_steps() { awk -v n="${CLIPS:?}" -v q="${NEG:-0.1}" -v b="${BATCH:-4}" -v k="${NNEG:-1}" 'BEGIN{x=n*q-1e-9; g=int(x); if(g<x)g++; if(g<1)g=1; p=n-g; m=b-k; s=int(p/m); if(s*m<p)s++; print s}'; }
# scale_prepare <tag: wan|wan21|cogvideox> <ckpt 폴더 이름> <H> <W> <T>: 학습 latent 를 GPU 마다 나눠 만들고 합침 (끝난 clip 은 건너뜀). pool_init 뒤에 부름.
scale_prepare() {
  [[ "${TRAIN_SCALE:-auto}" == fixed ]] && return 0
  local tag="$1" ck="$2" h="$3" w="$4" t="$5" n="${#POOL_GPUS[@]}" k py="$(scale_py)"; local -a cmd pids=()
  local data; data="$(dirname "$(wd_data "${ck}" latents x)")/${tag}_${h}x${w}_T=${t}_openvid${CLIPS}"
  # TRAIN_DATA_SHARED = 이 공용 캐시 (여기서만 만듦): B9·B14·B18 은 DATA 가 이 값이면 aux_data 를 돌리지 않고 manifest.json 을 다시 쓰지 않음 (읽기만;
  #   clip 목록은 train.py·b18_train --expect_clips 가 lock 안에서 확인). method 마다 복사하지 않음 (5B 64k clip ≈ 1.3 TB).
  export AUX_FULL_ID=1 WAN_DATA_DIR="${data}" B18_DATA="${data}" B16_DATA_DIR="${data}" COG_DATA_DIR="${data}" TRAIN_EXTRA="--lazy_data 1 --epochs 1" TRAIN_DATA_SHARED="${data}"
  case "${tag}" in
    cogvideox) cmd=(-m utils_local.lora_train.cogvideox prep --batch_size 1);;
    wan21) cmd=(-m utils_local.jepa_reward.aux_data --backbone wan21);;
    *) cmd=(-m utils_local.jepa_reward.aux_data);;
  esac
  cmd=(env PYTHONPATH="${ROOT}" PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1 AUX_FULL_ID=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 "${py}" "${cmd[@]}" --ckpt "${ROOT}/ckpt/original_ckpt/ours/${ck}" --clips "${TRAIN_LIST_CSV}" --root "${ROOT}" --out "${data}" --limit "${CLIPS}" --H "${h}" --W "${w}" --T "${t}")
  echo "[scale] 학습 latent → ${data#"${ROOT}"/} (GPU ${n} 장으로 나눔)"
  if [[ "${DRY_RUN:-0}" == 1 ]]; then echo "+ ${cmd[*]} --shard_id 0..$((n - 1)) --num_shards ${n}"; echo "+ ${cmd[*]} --merge_only 1"; return 0; fi
  for ((k = 0; k < n; k++)); do CUDA_VISIBLE_DEVICES="${POOL_GPUS[k]}" "${cmd[@]}" --shard_id "${k}" --num_shards "${n}" & pids+=($!); done
  local rc=0 r; for k in "${pids[@]}"; do wait "${k}"; r=$?; if (( r != 0 && rc == 0 )); then rc="${r}"; kill "${pids[@]}" 2> /dev/null; fi; done
  (( rc == 0 )) || { echo "[scale] 학습 latent 실패 (같은 명령으로 이어서)" >&2; return "${rc}"; }
  "${cmd[@]}" --merge_only 1
}
