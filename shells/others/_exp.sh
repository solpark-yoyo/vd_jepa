#!/bin/bash
# 실험 key (사용자 2026-11-20: shell 안에서 TODO 번호를 배정하지 않음). 진입 shell 이 `source …/others/_exp.sh || exit 2` 로 부름.
#   EXP_NAME = 진입 shell 파일 이름 (.sh 뺀 것). 결과 key (TODO_ID: workdir·ckpt 경로·eval/<key>.json 에 이미 쓰인 값) 는 표 한 곳에서:
#   shells/others/physical_aware/_exp_keys.tsv  (EXP_NAME <tab> 결과 key <tab> 노션 번호 <tab> 짧은 이름). 새 실험은 결과 key 칸에 EXP_NAME.
#   표에 없으면 멈춤 (return 2). 같은 이름의 online·offline shell 은 같은 key.
EXP_NAME="$(basename "${BASH_SOURCE[1]:-$0}")"; EXP_NAME="${EXP_NAME%.new_layout}"; EXP_NAME="${EXP_NAME%.sh}"
_exp_row="$(awk -F'\t' -v e="${EXP_NAME}" '$1==e{print; exit}' "$(dirname "${BASH_SOURCE[0]}")/physical_aware/_exp_keys.tsv" 2> /dev/null)"
if [[ -z "${_exp_row}" ]]; then
  echo "[exp] ${EXP_NAME}: shells/others/physical_aware/_exp_keys.tsv 에 없음 (한 줄 더하기: <이름> <결과 key> <노션 번호> <짧은 이름>, tab 으로)" >&2; return 2
fi
IFS=$'\t' read -r _ TODO_ID EXP_NOTION EXP_TITLE < <(printf '%s\n' "${_exp_row}"); unset _exp_row   # here-string 은 bash 5.0 에서 tmp 파일을 씀 (DRY_RUN·읽기 전용; Codex r1)
