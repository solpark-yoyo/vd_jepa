- **MAJOR** — `utils_local/lora_train/cogvideox.py:356`: `batch_of()`가 매 epoch의 나머지 clip을 버립니다. CPU 재현에서 clip 5개·batch 2이면 1개가 누락되어 공식 VideoREPA와 표본 처리가 다릅니다. **수정:** CogVideoX에 마지막 불완전 batch를 보존하는 sampler를 적용하고 resume 지문에 버전을 추가하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:83`: 학습 seed·설정별 영상이 모두 `results/base/p00_s42.mp4`로 복사되어 이전 결과를 덮어씁니다. **수정:** 최종 영상과 판정 JSON 경로에도 `RUN_ID`를 포함하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:32`: 같은 clip 수의 서로 다른 CSV가 `DATA`를 공유합니다. A→B→A 실행 시 manifest의 누적 `src`가 학습 지문을 바꿔 원래 A의 resume도 거부됩니다. **수정:** latent 경로를 CSV·모델 지문별로 분리하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:38`, `shells/offline/main_results/run_B16.sh:149`: 학습 `--out`이 `ckpt/lora_ckpt/`여서 LoRA·`resume.pt`·설정을 허용된 결과 경계 밖에 씁니다. **수정:** 두 셸의 학습 출력 경로를 해당 실험의 `workdir/` 아래로 옮기세요.
- **MINOR** — `utils_local/physbench/b16_verdict.py:7`: 필수 점수의 유한성을 검사하지 않아 `inf`는 “예”, 빈 값·`nan`은 “아니오”로 판정됩니다. **수정:** 필수 SA·PC 값의 유한성과 범위를 검증하고 유효하지 않으면 오류 또는 “판단 불가”로 처리하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)