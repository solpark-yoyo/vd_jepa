#!/bin/bash
# 주제 B 폴더 조립 (online·offline 공통). 값 (SPLIT·T·FPS·BATCH …) 은 _cfg.sh 가 먼저 정함; 여기는 그 값으로 자리만 만든다.
#   data:  ${IP2_ROOT:-${PS_DATA_ROOT:-ROOT/datasets}/IntPhys2}/${SPLIT}
#   ckpt:  MODEL_KEY 를 주지 않으면 ckpt/original_ckpt/vjepa2-vitl-fpc64-256 (model.safetensors 가 있어야)
#   출력:  workdir/<MODE>/physical_aware/B1/B1_scores/<SPLIT>_T=<T>_fps=<FPS>/
need_ori
SPLIT="${SPLIT:-Main}"
IP2="${IP2_ROOT:-${PS_DATA_ROOT:-${ORI_DIR}/datasets}/IntPhys2}/${SPLIT}"
if [[ -z "${MODEL_KEY:-}" ]]; then
  c="${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256"
  [[ -f "${c}/model.safetensors" ]] && MODEL_KEY="${c}"   # 가중치 파일까지 있어야
fi
T="${T:-16}"; FPS="${FPS:-4}"; BATCH="${BATCH:-1}"; B1_MAX_HOURS="${B1_MAX_HOURS:-18}"; YIELD_GPU="${YIELD_GPU:-0}"
B1_DIR="${RES_ROOT}/B1"
B1_OUT="${B1_DIR}/B1_scores/${SPLIT}_T=${T}_fps=${FPS}"
