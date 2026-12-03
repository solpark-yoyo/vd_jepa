- **MAJOR** — `shells/offline/main_results/run_B16.sh:89`: `B16_ARMS`에 `videorepa_released`를 지정하면 Wan에서도 LoRA 없는 baseline을 그 이름으로 생성·평가합니다. **수정:** Wan에서는 해당 arm을 제외하거나 즉시 오류로 종료하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:35`, `shells/offline/main_results/run_B16.sh:93`, `:137`: LoRA·`resume.pt`는 `ckpt/`, 학습 latent·teacher cache는 `datasets/`에 기록하여 지정된 출력 경계를 벗어납니다. **수정:** 모든 신규 산출물과 cache를 `workdir/` 아래로 옮기세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:59`: 설정별 LoRA는 분리하지만 `train_log.csv`는 공유합니다. 설정 A→B→A로 실행하면 완료된 A 학습은 건너뛰면서 B의 loss를 A의 완료 요약에 사용합니다. **수정:** 작업 시작 전에 설정 지문을 비교해 변경을 거부하거나 전체 기록을 설정·seed별로 분리하세요.
- **MAJOR** — `shells/online/physical_aware/run_B16_smoke.sh:70`: 영상 복사의 `cp`·`mv` 실패를 검사하지 않아 `results/`에 영상이 없어도 `완료`로 기록합니다. **수정:** 복사 실패 시 `die`를 호출하고 예상 영상의 존재를 확인한 뒤 완료 처리하세요.
- **MINOR** — `shells/online/physical_aware/run_B16_smoke.sh:46`, `shells/offline/main_results/run_B16.sh:81`: 자식 프로세스만 중단되면 smoke는 반환값 130·143을 모두 `실패`로 바꾸고, offline도 SIGTERM의 143을 `실패`로 기록합니다. **수정:** 두 shell에서 130·143을 `중단`으로 처리하고 종료 코드를 보존하세요.
- **MINOR** — `shells/offline/main_results/run_B16.sh:175`: 표 생성 명령만 `PYTHONDONTWRITEBYTECODE=1`을 빠뜨려 `utils_local/` 아래에 `__pycache__`를 생성할 수 있습니다. **수정:** 해당 명령에도 같은 환경변수 또는 Python `-B`를 적용하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 2 MINOR)