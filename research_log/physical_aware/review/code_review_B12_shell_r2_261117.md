- **MAJOR** — `shells/common/physical_aware/B12.sh:166`: `reused_from.txt`만 있으면 재검증 없이 건너뛰므로, 중단 후 같은 경로의 평가기 가중치를 교체하면 이전·새 평가 점수가 섞일 수 있습니다. **수정:** 재개할 때도 결과 완전성과 평가기 fingerprint를 확인하십시오.
- **MAJOR** — `shells/common/physical_aware/B12.sh:55`: B11의 생성 크기·측정 간격만 가져오고 모델 일치 여부는 검사하지 않아, `MODEL_KEY` 변경 시 서로 다른 모델의 VJS를 합쳐 선호 짝 임계값을 계산합니다. **수정:** B11과 extra pool의 모델 fingerprint·측정 조건을 검증하고 불일치하면 재측정하십시오.
- **MAJOR** — `shells/common/physical_aware/B12.sh:66`: 설정 불일치를 거부하는 `die`가 `_todo.sh`의 `finish`를 호출하여 기존 `eval/B12.json`을 실패 결과로 덮어씁니다. **수정:** 설정 검증 실패는 기존 결과를 기록·변경하지 않는 경로로 종료하십시오.
- **MAJOR** — `shells/common/physical_aware/B12.sh:175`: B9 복사 중 일부 디렉터리만 rename된 뒤 중단되면 `b12_reuse.py:142`가 재시도를 거부합니다. 안내된 `B12_REUSE=0`도 `cond.txt` 불일치로 막힙니다. **수정:** 중간 복사 상태를 식별하여 같은 명령으로 복구하도록 만드십시오.
- **MINOR** — `shells/common/physical_aware/B12.sh:71`, `:209`: 학습용 pair latent cache와 `train_log.csv` 사본을 `workdir/`에 기록하여 지정한 저장 규칙을 벗어납니다. **수정:** cache는 `datasets/physical_aware/aux_latents/`, 학습 로그는 `ckpt/lora_ckpt/`에 두십시오.
- **MINOR** — `shells/online/physical_aware/run_B12.sh:29`: source하는 `_cfg.sh:16`이 `DRY_RUN=1`에서도 `mkdir`를 실행합니다. **수정:** 디렉터리 생성을 `DRY_RUN` 조건으로 보호하십시오.
- **MINOR** — `shells/common/physical_aware/_todo.sh:35` — 두 `run_B12.sh` 공통: ROOT로 `cd`한 뒤 상대 경로 `$0`으로 재실행하므로, 상위 폴더에서 상대 경로로 호출한 `DETACH=1` 실행이 실패합니다. **수정:** `cd` 전에 실행 스크립트의 절대 경로를 확보하십시오.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 3 MINOR)