- `shells/others/physical_aware/lora_loss_arms_body.sh:187` — **MAJOR** — `B9_RW_READY=1`은 캐시의 클립 목록과 그룹을 검증하지 않아 다른 실험의 점수로 가중치를 계산할 수 있습니다. 수정: 캐시의 입력·그룹·측정 조건 지문과 학습 stem을 검증하세요.
- `shells/others/physical_aware/vjs_triplet_pref_body.sh:202` — **MAJOR** — `TP_ARMS=base`로도 표를 생성해 사전 지정된 DPO 비교가 빠진 표를 같은 경로에 덮어쓸 수 있습니다. 수정: 필수 비교 arm을 확인하고 arm 구성을 표 경로에 반영하세요.
- `shells/others/check/gpu_yield.sh:29` — **MAJOR** — `LAST_FILE`이 없고 GPU가 계속 비어 있으면 대기 시작 시각이 매번 초기화되어 영원히 진행하지 않습니다. 수정: 최초 대기 시각을 저장해 유지하세요.
- `shells/others/check/gpu_yield.sh:34` — **MAJOR** — 서버의 다른 GPU나 자체 작업에 프로세스가 있어도 대기하므로 실행이 무한히 막힐 수 있습니다. 수정: 대상 GPU와 프로세스 분류에 맞춰 진행 조건을 검사하세요.
- `shells/others/check/gpu_yield.sh:14` — **MAJOR** — `DRY_RUN=1` 검사 전에 디렉터리와 로그·공유 상태 파일을 생성하거나 갱신합니다. 수정: 모든 쓰기를 `DRY_RUN` 분기 뒤로 옮기세요.
- `shells/others/physical_aware/lora_loss_arms_body.sh:118` — **MAJOR** — LoRA와 재개 체크포인트를 `workdir/` 밖의 `${ORI_DIR}/ckpt/lora_ckpt/`에 씁니다. 수정: 학습 산출물 경로를 `${ROOT}/workdir/` 아래로 옮기세요.
- `shells/others/physical_aware/vjs_triplet_pref_body.sh:94` — **MAJOR** — 선호 학습의 LoRA와 재개 체크포인트도 `workdir/` 밖에 씁니다. 수정: 학습 출력 경로를 `${ROOT}/workdir/` 아래로 옮기세요.
- `shells/others/check/gpu_yield.sh:13` — **MINOR** — 기본 상태·로그 파일이 `workdir/` 밖인 `$HOME/tmp`에 기록됩니다. 수정: 공용 상태 경로를 `workdir/` 아래로 옮기세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 1 MINOR)