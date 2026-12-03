- **MAJOR** — `utils_local/physical_aware/b12_train.py:61`: checkpoint 지문이 파일 크기·초 단위 mtime에 의존하므로 이를 유지한 가중치 교체를 감지하지 못하고 다른 reference로 재개합니다. **수정:** 가중치·설정의 내용 해시를 재개 조건에 포함하세요.
- **MAJOR** — `utils_local/physical_aware/b12_train.py:49`: 데이터 지문이 manifest만 해시하여, cache 갱신 중단 등으로 실제 `.pt`가 변경되어도 기존 학습을 이어가거나 완료로 건너뜁니다. **수정:** 실제 pair cache 파일의 내용 해시를 계산하고 재개·완료 검사에서 검증하세요.
- **MAJOR** — `utils_local/physical_aware/b12_train.py:38`: `batch_of`가 불완전한 마지막 batch를 버립니다(`n=5, batch_size=2`이면 epoch마다 한 짝 누락). **수정:** permutation을 epoch 간 이어 사용하는 기존 `batch_of_v2`로 교체하세요.
- **MAJOR** — `utils_local/physical_aware/b12_train.py:90`: 기본 B12 shell이 `--out`에 `ckpt/lora_ckpt/...`를 전달하므로 `train_log.csv`와 `loss_curve.*`가 지정된 `workdir/` 밖에 저장됩니다. **수정:** 로그·곡선 출력 경로를 `workdir/.../record/`·`eval/`로 분리하세요.
- **MINOR** — `utils_local/physical_aware/b12_train.py:69`: 재개 설정 검사 전에 `conf.json`을 덮어써, 설정 불일치로 실행이 거부되어도 기존 실험의 설정 기록이 바뀝니다. **수정:** 모든 재개 검사를 통과한 뒤 설정을 원자적으로 저장하세요.
- **MINOR** — `utils_local/physical_aware/b12_train.py:122`: checkpoint 교체 후 CSV 기록 전에 중단되면 재개가 해당 step을 건너뛰어 로그·손실 곡선에 영구 누락이 생깁니다. **수정:** checkpoint에 해당 로그 행을 함께 저장하고 재개 시 CSV를 복구하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 2 MINOR)