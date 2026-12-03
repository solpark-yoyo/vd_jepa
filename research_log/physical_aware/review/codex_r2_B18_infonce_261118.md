- **MAJOR** — `utils_local/physical_aware/b18_train.py:111`: `B18_EVAL_SEED`만 변경해도 split 절대경로가 달라지지만 LoRA 저장 경로는 같아, 동일 학습 결과의 재사용·재개가 `conf` 불일치로 중단됩니다. **수정:** split 동일성은 내용 hash로 비교하고 절대경로는 기록용으로 분리하세요.
- **MAJOR** — `shells/online/physical_aware/run_B18.sh:138`: 학습 산출물인 `lora.safetensors`, `resume.pt`, `clean_feats.pt`, `conf.json`을 허용된 `workdir/` 밖의 `ckpt/lora_ckpt/`에 저장합니다. **수정:** `lora_dir()`를 `workdir/` 아래로 옮기세요.
- **MINOR** — `shells/online/physical_aware/run_B18.sh:152`: `gpu_yield`가 기본적으로 `~/tmp/gpu_foreign_last_seen`과 `.log`를 쓰며, 111행의 GPU 잠금도 `~/tmp/`에 생성됩니다. **수정:** `LAST_FILE`과 `GPU_LOCK`을 모든 관련 작업이 공유하는 허용된 `workdir/` 경로로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)