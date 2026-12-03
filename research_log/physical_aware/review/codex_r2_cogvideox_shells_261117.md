- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:32`: `HP`에 `SEED`가 없어 seed를 바꿔도 학습 로그·생성 폴더를 공유합니다. 중단된 실행끼리 로그가 섞이고 생성은 LoRA 지문 충돌로 실패합니다. **수정:** seed를 `HP`와 기록·생성·결과 경로에 포함하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:94`: 서로 다른 실험이 같은 `DATA`와 manifest를 갱신합니다. 별도 `B16_SETTING`으로 2 clip→전체 clip을 실행하면, 원래 2 clip 실행의 재개도 누적된 `src` 때문에 설정 불일치로 거부됩니다. **수정:** latent를 `workdir/` 아래 CSV 지문·clip 제한별 독립 경로에 저장하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:35`, `shells/offline/main_results/run_B16.sh:138`: 학습의 `--out`이 `ckpt/lora_ckpt/`여서 LoRA·`resume.pt`·설정 파일을 허용된 결과 폴더 `workdir/` 밖에 씁니다. **수정:** 두 shell의 학습 출력 경로를 해당 실험의 `workdir/` 아래로 옮기세요.
- **MINOR** — `shells/online/physical_aware/run_B16_smoke.sh:42`, `shells/offline/main_results/run_B16.sh:72`: `finish()`는 JSON 쓰기·rename 실패 후에도 성공 메시지를 출력하고 0을 반환합니다. **수정:** 저장 실패를 비정상 종료로 전파하고 저장 성공 후에만 완료를 출력하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 1 MINOR)