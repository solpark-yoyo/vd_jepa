#!/bin/bash
# B9·B13 공통 (2026-11-18 workdir 규칙, shells/others/_paths.sh): B9_* 값 (_cfg.sh) → 평가 설정 이름 · arm 마다 method 폴더.
#   lora_loss_arms_body.sh·wmreward_bon_body.sh 가 source (_todo.sh·_paths.sh 다음, WAN·EP 를 정한 뒤). 함수만 정의하고 B9_CKPT·NCLIP·PSET·SETTING 을 정함.
#   method 폴더 = workdir/<바탕 ckpt 이름>/<method>/res=…/clips=…/steps=…/lr=…/rank=…/batch=…/<method key>/seed=S
#     (key 는 ckpt/lora_ckpt 의 hp 폴더 이름 조각과 1:1: videorepa = teacher·layer·ds·coef·margin, aprx_vjs = lam_mode (gradnorm 이면 빠짐)·lam·topk·jT·js,
#      vjs_draft = topk·jT·js, vjs_rw·vjs_rw_temporal = beta·sign·group·jT·js; baseline = 설정 폴더 없음, wmreward = ncand)
#   평가 설정 = <prompt 묶음>_seed<seed0>[x<seed 수>]_<GEN_H>x<GEN_W>x<GEN_T>
#     prompt 묶음: B9_PROMPT_SET 이 있으면 그것, videophy.txt 전체 = vp<줄 수> (344), 앞 N = vpfirst<N>, prompts_vp10.txt = vp10, 다른 파일은 B9_PROMPT_SET 필요.
B9_CKPT="$(basename "${WAN:?WAN 을 먼저}")"
NCLIP="${B9_CLIPS/#0/all}"
b9_prompt_set() {
  if [[ -n "${B9_PROMPT_SET:-}" ]]; then echo "${B9_PROMPT_SET}"; return 0; fi
  local n lim="${B9_EVAL_LIMIT:-0}"
  [[ -f "${EP:?EP 를 먼저}" ]] || { echo "[B9] 평가 prompt 파일 없음: ${EP}" >&2; return 2; }
  n="$(grep -v '^[[:space:]]*#' "${EP}" | grep -c '[^[:space:]]')"
  case "$(basename "${EP}")" in
    videophy.txt) if (( lim == 0 || lim >= n )); then echo "vp${n}"; else echo "vpfirst${lim}"; fi;;
    prompts_vp10.txt) if (( lim == 0 || lim >= n )); then echo "vp${n}"; else echo "[B9] prompts_vp10.txt 의 일부 → B9_PROMPT_SET=<이름>" >&2; return 2; fi;;
    *) echo "[B9] 평가 prompt ${EP} 의 묶음 이름을 모름 → B9_PROMPT_SET=<이름>" >&2; return 2;;
  esac
}
PSET="$(b9_prompt_set)" || { echo "[B9] 평가 prompt 묶음 이름 실패" >&2; exit 2; }
SETTING="$(wd_setting "${PSET}" "${B9_EVAL_SEED0}" "${B9_EVAL_SEEDS}" "${B9_GEN_H}x${B9_GEN_W}x${B9_GEN_T}")" || exit 2
b9_keys() {   # b9_keys <arm (code 이름)> → k=v 줄 (baseline 은 없음)
  local c=("res=${B9_H}x${B9_W}x${B9_T}" "clips=${NCLIP}" "steps=${B9_STEPS}" "lr=${B9_LR}" "rank=${B9_RANK}" "batch=${B9_BATCH}")
  case "$1" in
    baseline) return 0;;
    base) ;;
    videorepa) c+=("teacher=${B9_REPA_TEACHER}" "layer=${B9_REPA_LAYER}" "ds=${B9_REPA_DS}" "coef=${B9_REPA_COEF}" "margin=${B9_REPA_MARGIN}");;
    aprx_vjs_loss) c+=("lam_mode=${B9_VJS_LAMBDA_MODE}" "lam=${B9_VJS_LAMBDA0}" "topk=${B9_VJS_K}" "jT=${B9_VJS_JT}" "js=${B9_VJS_JSTRIDE}");;
    vjs_draft) c+=("topk=${B9_VJS_K}" "jT=${B9_VJS_JT}" "js=${B9_VJS_JSTRIDE}");;
    vjs_rw|vjs_rw_contrastive) c+=("beta=${B9_RW_BETA}" "sign=${B9_RW_SIGN}" "group=${B9_RW_GROUP}" "jT=${B9_JT}" "js=${B9_JSTRIDE}");;
    *) echo "[B9] arm '$1' 의 설정 key 를 모름 (_lora_loss_arms_dirs.sh b9_keys)" >&2; return 2;;
  esac
  printf '%s\n' "${c[@]}" "seed=${B9_SEED}"
}
b9_mdir() {   # b9_mdir <arm> → method 폴더
  local k
  k="$(b9_keys "$1")" || return 2
  # shellcheck disable=SC2086
  wd_method_dir "${B9_CKPT}" "$1" ${k}
}
# 표 tag: _paths.sh 의 폴더 이름 규칙 (영문·숫자·._+-) 에 "=" 가 없어 clips8_steps40_seed0 꼴
B9_TAG="${B9_TABLE_TAG:-clips${NCLIP}_steps${B9_STEPS}_seed${B9_SEED}}"
B9_RW_NAME="res=${B9_H}x${B9_W}x${B9_T}_clips=${NCLIP}_jT=${B9_JT}_js=${B9_JSTRIDE}$(if [[ -f "${TRAIN_LIST_CSV:-}" ]]; then printf '_list=%s' "$(sha256sum "${TRAIN_LIST_CSV}" | cut -c1-8)"; fi)"   # 학습 clip 정확 VJS (rw) 캐시 이름 (wd_data <ckpt> rw <이름>). 자동 규모는 목록 지문을 붙여 clip 수만 같은 다른 목록과 섞이지 않음
