- `utils_local/physical_aware/vjs_grpo.py:305` — **MAJOR**: 직접 실행 기본값 `T=17`, `vjs_T=16`, `vjs_stride=6`에서는 VJS 입력 16장 중 마지막 프레임이 15번 반복되어 움직임을 거의 반영하지 못합니다. **수정:** 호환되는 기본값을 쓰고 영상 길이와 VJS 샘플링 설정을 검증하세요.
- `utils_local/physical_aware/vjs_grpo.py:286` — **MAJOR**: `--stop_after`로 중단한 뒤 같은 명령을 재실행하면 `>=` 조건이 이후 매 iteration마다 참이어서 계속 중단됩니다. **수정:** 이미 지난 중단 지점은 무시하도록 조건을 바꾸세요.
- `utils_local/physical_aware/vjs_grpo.py:193` — **MAJOR**: 로그 행을 쓰다 중단되면 불완전한 행의 iteration 번호만 보고 복구를 건너뛰며, 다음 행이 그 뒤에 붙을 수 있습니다. **수정:** 재개 시 체크포인트 기준으로 로그를 정리하고 저장된 마지막 행을 복원하세요.
- `utils_local/physical_aware/vjs_triplet_real.py:394` — **MAJOR**: `--batch_size`가 음수면 인코딩 루프가 실행되지 않지만 새 입력 지문은 저장되어, 기존 latent·embedding이 변경된 입력의 결과로 잘못 재사용될 수 있습니다. **수정:** 인코딩 전에 `batch_size >= 1`을 검증하세요.
- `shells/others/physical_aware/vjs_triplet_pref_body.sh:96` — **MAJOR**: LoRA, 체크포인트와 학습 로그를 `workdir/` 밖의 `${ORI_DIR}/ckpt/lora_ckpt/`에 씁니다. **수정:** 학습 산출물을 해당 `workdir/` 아래에 두고 평가 경로도 함께 바꾸세요.
- `shells/others/physical_aware/vjs_triplet_real_body.sh:27` — **MAJOR**: 추출한 영상과 인덱스를 `workdir/` 밖의 `${ROOT}/datasets/ssv2/videos`에 씁니다. **수정:** 추출 대상과 후속 입력 경로를 `workdir/` 아래로 옮기세요.
- `utils_local/physical_aware/vjs_triplet_progress.py:35` — **MINOR**: 마지막 CSV 행이 개행 전에 잘려도 열 수가 맞으면 보존되고, `setdefault`가 체크포인트의 정상 행 복원을 막습니다. **수정:** 미완성 마지막 행을 제거하고 체크포인트의 마지막 행으로 덮어쓰세요.
- `utils_local/physical_aware/b12_train.py:103` — **MINOR**: `vjs_triplet_dpo_train --save_every 3`이 저장 이후 중단된 뒤 `b12_train`으로 교차 재개하면 체크포인트보다 뒤의 로그가 남아 step이 중복됩니다. **수정:** 공유 파일을 바꾸지 않는 조건에서 교차 재개 전 로그 정리 진입점을 제공하거나 해당 경로를 비지원으로 명시하세요.
- `shells/others/physical_aware/vjs_triplet_pref_body.sh:220` — **MINOR**: 허용된 `TP_ARMS=base TP_TABLE=1` 실행에서 DB가 없으면 `db_summary.json` 읽기가 실패해도 빈 요약으로 완료를 기록합니다. **수정:** DB 요약이 있을 때만 읽고 명령 치환 실패를 전파하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 3 MINOR)