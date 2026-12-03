#!/bin/bash
# 주제 B (physical_aware) 공통 값: IntPhys 2 자리, V-JEPA 2 가중치, 측정 조건. run_B*.sh 가 _todo.sh 다음에 source.
#   data:  ${PS_DATA_ROOT:-ROOT/datasets}/IntPhys2/${SPLIT}  (IP2_ROOT=<IntPhys2 폴더> 로 직접)
#   ckpt:  MODEL_KEY 를 주지 않으면 ckpt/original_ckpt/vjepa2-vitl-fpc64-256 (model.safetensors 가 있어야)
#   출력:  workdir/exp_main/physical_aware/B1/B1_scores/<SPLIT>_T=<T>_fps=<FPS>/ (scores.jsonl, timing.csv, sv/, b1_budget.json)
need_ori
SPLIT="${SPLIT:-Main}"
IP2="${IP2_ROOT:-${PS_DATA_ROOT:-${ORI_DIR}/datasets}/IntPhys2}/${SPLIT}"
if [[ -z "${MODEL_KEY:-}" ]]; then
  c="${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256"
  [[ -f "${c}/model.safetensors" ]] && MODEL_KEY="${c}"   # 가중치 파일까지 있어야
fi
T="${T:-16}"; FPS="${FPS:-4}"; BATCH="${BATCH:-1}"
B1_DIR="${RES_ROOT}/B1"
B1_OUT="${B1_DIR}/B1_scores/${SPLIT}_T=${T}_fps=${FPS}"
