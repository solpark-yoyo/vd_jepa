- `shells/common/physical_aware/B14.sh:36` — **MAJOR**: 학습 hash에 `train.py`, `base.py`, `wan.py`가 빠져 해당 코드가 바뀌어도 이전 LoRA를 완료 처리하거나 이전 checkpoint에서 재개합니다. **수정:** 실제 학습 코드 지문을 폴더 hash와 resume `conf`에 포함하세요.
- `utils_local/physical_aware/b14_report.py:126` — **MAJOR**: 요약 JSON은 `n`만 확인해, 정상 per-video 점수와 모순되는 평균·비율이나 `NaN`도 `status=ok`로 출력합니다(VideoPhy-2도 동일). **수정:** 검증한 per-video 점수에서 요약값을 재계산하고 JSON과 대조하세요.
- `utils_local/physical_aware/b14_report.py:135` — **MAJOR**: 생성 설정의 누락 키를 `None`으로 채워 비교하므로 모든 arm의 `gen_conf.json={}`, 평가기 `ckpt={}`도 조건 검증을 통과합니다. **수정:** 필수 설정·지문 필드의 존재와 유효성을 확인한 뒤 arm 간 비교하세요.
- `utils_local/lora_train/train.py:125` — **MINOR**: 사용하지 않는 clip까지 포함한 `man["src"]` 전체를 hash하므로 공유 cache에 다른 clip이 추가되면 동일 학습의 재개도 거부됩니다. **수정:** `src`를 실제 학습 `stems`로 제한해 hash하세요.
- `utils_local/lora_train/train.py:173` — **MINOR**: `resume.pt`의 설정을 검사하기 전에 `conf.json`을 덮어써, 설정 불일치로 중단해도 기존 실험 메타데이터가 바뀝니다. **수정:** resume 검증을 통과한 뒤 `conf.json`을 원자적으로 저장하세요.
- `shells/common/physical_aware/B14.sh:100` — **MINOR**: trainer의 출력 경로가 `ckpt/...`여서 결과인 `train_log.csv`, `loss_curve.*`도 `workdir/` 밖에 저장됩니다. **수정:** checkpoint와 결과 출력 경로를 분리해 로그·곡선을 `workdir/.../{record,eval}`에 직접 저장하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 3 MINOR)