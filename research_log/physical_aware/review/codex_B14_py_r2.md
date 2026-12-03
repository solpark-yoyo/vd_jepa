- **MAJOR** — `utils_local/physical_aware/b14_report.py:132`: 기준 arm이 없거나 `missing`이면 caption 검사를 건너뛰어, 파일명은 같지만 prompt가 다른 평가 결과도 합칩니다. **수정:** 기준 arm 유무와 무관하게 모든 arm의 `(video, caption)` 집합을 비교하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:148`: `NaN` 점수 차이를 평균에서는 제외하면서 부호 집계에서는 동점으로 세어 `pairs`·평균·검정의 표본이 달라집니다. **수정:** per-video 점수의 유한성과 범위를 집계 전에 검증하세요.
- **MINOR** — `utils_local/physical_aware/b14_report.py:58`: 중간 step의 `total/base/aux/lambda`는 유한성을 검사하지 않고, 마지막 구간의 누락된 `d`는 제외하여 불완전한 로그도 감소 gate를 통과할 수 있습니다. **수정:** 전체 행의 수치를 검증하고 `d` 판정에는 마지막 구간의 모든 `d`를 요구하세요.
- **MINOR** — `utils_local/physical_aware/b14_report.py:100`: shell이 지원하는 `B14_VP2=0`으로 실행하면 정상 VideoPhy 결과까지 arm 전체를 `missing`으로 처리해 표에서 빠집니다. **수정:** VideoPhy-2 비활성화를 전달받아 해당 열만 비우세요.
- **MINOR** — `utils_local/lora_train/train.py:207`: B14의 `--out`은 `ckpt/lora_ckpt/...`이므로 `train_log.csv`와 `loss_curve.*`도 `workdir/` 밖에 기록됩니다. **수정:** checkpoint와 로그·곡선 출력 경로를 분리하여 결과는 `workdir/` 아래에 저장하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 3 MINOR)