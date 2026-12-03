#!/bin/bash
# =====================================================================================================
# Check: Codex code review (읽기만) — 고른 파일을 codex exec 로 검토, 결과 md 는 research_log/<topic>/review/
#   Run:     TOPIC=<topic> bash shells/others/check/codex_review.sh <파일·폴더 …>
#            (MODEL=gpt-6.1-terra, EFFORT=ultra (2026-11-20 사용자 지정; env 로 덮어씀), PROMPT=<prompt md, 기본 utils_local/check/codex_review_prompt.md>, NAME=<결과 이름>)
#   하는 것: codex exec -s read-only -m ${MODEL} (ROOT 에서) → research_log/${TOPIC}/review/${NAME}.md (+ .jsonl 원본, .err)
#   Dry-run: DRY_RUN=1 … (명령과 결과 자리만 출력)
#   혼잡:    .jsonl 에 "Selected model is at capacity" 가 이어지면 기다리지 말고 끊은 뒤 다른 모델로 같은 명령을 다시 돌린다
#            (예 MODEL=gpt-6.1-sol EFFORT=ultra TOPIC=… NAME=… bash …; 모델 목록은 ~/.codex/models_cache.json). 자동 대체는 하지 않음.
#   주의:    codex 명령이 PATH 에 있어야 함 (없으면 exit 3). 파일을 고치지 않는다 (-s read-only). 고칠 것은 사람이 판단.
# =====================================================================================================
_d="$(dirname "${BASH_SOURCE[0]}")"; if [[ -f "${_d}/../_common.sh" ]]; then source "${_d}/../_common.sh"; else source "${_d}/../../others/_common.sh"; fi   # shells/others/check/ 로 옮겨진 뒤에도
cd "${ROOT}" || exit 1
[[ $# -gt 0 ]] || { echo "사용: TOPIC=<topic> bash shells/others/check/codex_review.sh <파일·폴더 …>" >&2; exit 2; }
TOPIC="${TOPIC:?TOPIC=<research_log 아래 topic 이름>}"
MODEL="${MODEL:-gpt-6.1-terra}"; EFFORT="${EFFORT:-ultra}"; PROMPT="${PROMPT:-utils_local/check/codex_review_prompt.md}"
NAME="${NAME:-code_review_$(date +%y%m%d_%H%M)}"; OUTD="research_log/${TOPIC}/review"
echo "[codex_review] topic=${TOPIC} model=${MODEL} effort=${EFFORT} files=$* → ${OUTD}/${NAME}.md"
# codex 가 PATH 에 없으면 nvm node bin 에서 찾음 (이 4090 은 ~/.nvm/versions/node/v20.20.2/bin)
if ! command -v codex > /dev/null; then for d in "${HOME}"/.nvm/versions/node/*/bin; do [[ -x "${d}/codex" ]] && { PATH="${d}:${PATH}"; break; }; done; fi
if [[ "${DRY_RUN}" != 1 ]]; then
    command -v codex > /dev/null || { echo "Error: codex 명령이 없음" >&2; exit 3; }
    mkdir -p "${OUTD}"
fi
body="$(cat "${PROMPT}")

검토할 파일 (ROOT 기준): $*"
cmd=(codex exec -s read-only -m "${MODEL}" -c "model_reasoning_effort=${EFFORT}" --json --output-last-message "${OUTD}/${NAME}.md" "${body}")
if [[ "${DRY_RUN}" == 1 ]]; then run_cmd "${cmd[@]}"; rc=0
else echo "+ codex exec -s read-only -m ${MODEL} … > ${OUTD}/${NAME}.jsonl"; "${cmd[@]}" > "${OUTD}/${NAME}.jsonl" 2> "${OUTD}/${NAME}.err"; rc=$?; fi; echo "[Done] codex_review exit ${rc} → ${OUTD}/${NAME}.md"; exit ${rc}
