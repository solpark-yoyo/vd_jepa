- **MAJOR** — `utils_local/lora_train/cogvideox.py:134`: `--root`가 재사용 조건에 없어, 상대경로·크기·mtime이 같은 다른 영상에도 이전 latent를 재사용합니다. **수정:** 원본 절대경로와 내용 지문을 cache 검증에 포함하세요.
- **MAJOR** — `utils_local/lora_train/cogvideox.py:410`: `batch_of()`가 마지막 불완전 batch를 버립니다(CPU 재현: clip 5개·batch 2에서 매 epoch 1개 누락). **수정:** CogVideoX에만 공식 DataLoader처럼 마지막 batch를 보존하는 sampler를 적용하고 resume 지문에 버전을 추가하세요.
- **MAJOR** — `utils_local/lora_train/train.py:53`: CogVideoX도 기본 2-step인데, 공식 optimizer 경로의 두 update는 모두 학습률이 0이므로 가중치가 그대로인 LoRA를 완료 저장합니다. **수정:** Wan 기본값은 유지하고 CogVideoX 기본 step을 최소 3으로 설정하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:151`, `shells/offline/main_results/run_B16_memtest.sh:35`, `shells/online/physical_aware/run_B16_smoke.sh:40`: LoRA·`resume.pt`·설정을 허용된 `workdir/` 밖의 `ckpt/lora_ckpt/`에 기록합니다. **수정:** 세 shell의 학습 출력과 생성 시 참조 경로를 해당 실험의 `workdir/` 아래로 옮기세요.
- **MAJOR** — `utils_local/lora_train/train.py:210`: 기본 REPA cache가 입력 `--data` 아래에 생성되어, 입력이 `datasets/`에 있으면 금지된 쓰기가 발생합니다. **수정:** CogVideoX의 기본 teacher cache를 `workdir/` 아래로 지정하세요.
- **MINOR** — `utils_local/lora_train/train.py:318`: `_plot_loss()`가 PNG·JSON을 직접 덮어써 중단 시 손상될 수 있고, 마지막 step 이후 재개하면 복구하지 않습니다. **수정:** plot도 tmp → rename으로 저장하고 완료 재개 시 누락·손상을 복구하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)