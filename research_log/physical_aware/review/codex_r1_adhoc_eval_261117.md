- **MAJOR** — `utils_local/physbench/videophy_eval.py:46`: 중단으로 잘린 점수 `0.`도 유효한 `0.0`으로 읽어 재평가를 건너뜁니다. **수정:** 완결된 CSV 레코드만 인정하고 append 전에 손상된 마지막 레코드를 복구하세요.
- **MAJOR** — `utils_local/physbench/videophy_eval.py:152`: v1 지문 승격 시 같은 크기로 교체된 checkpoint나 크기·초 단위 mtime이 같은 변경 영상을 통과시켜 이전 점수를 재사용합니다. **수정:** v1 기록은 재평가한 뒤 v2 지문으로 저장하세요.
- **MAJOR** — `shells/online/physical_aware/adhoc/b3_metrics.sh:11`: 모든 arm의 caption을 `B3/gen_after/list.csv`에서 읽으므로 B3b·B4의 prompt나 목록이 달라지면 잘못된 caption·평가 집합을 사용합니다. **수정:** 각 arm의 실제 `gen_before/list.csv` 또는 `gen_after/list.csv`를 읽으세요.
- **MAJOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:19`, `shells/online/physical_aware/adhoc/b3_metrics.sh:11`: caption 생성·교체 실패 후에도 평가를 진행하여 기존 caption으로 성공 처리할 수 있으며, `b2c_vp10.sh:20`의 복사 실패도 무시합니다. **수정:** 입력 준비 단계마다 실패를 검사하고 즉시 종료하세요.
- **MAJOR** — `shells/online/physical_aware/adhoc/b3_metrics.sh:10`: 대상 shell 5개 모두 `DRY_RUN`을 검사하지 않아 `DRY_RUN=1`에서도 생성·평가·파일 쓰기를 실행합니다. **수정:** 모든 변경 명령을 `DRY_RUN` 분기로 보호하세요.
- **MINOR** — `utils_local/physbench/videophy_eval.py:92`: VideoPhy-2는 전체 task 추론이 끝나야 CSV를 저장하므로 중간에 중단되면 이미 평가한 영상까지 다시 계산합니다. **수정:** 영상별 진행분을 저장하고 재개 시 해당 기록을 읽으세요.
- **MINOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:5`: 대상 shell 5개의 `ROOT`가 특정 절대 경로로 고정되어 복제본에서도 원본 폴더를 읽고 원본 `workdir/`에 기록합니다. **수정:** `${BASH_SOURCE[0]}`를 기준으로 현재 저장소의 `ROOT`를 계산하세요.
- **MINOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:17`: `$L`, `$PY` 등 경로 인자가 따옴표 없이 확장되어 공백·glob 문자가 있으면 실행이 깨집니다(다른 대상 shell도 동일). **수정:** 경로 인자를 인용하고 선택적 `--lora` 인자는 배열로 구성하세요.
- **MINOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:3`: 헤더는 두 평가기의 SA·PC를 모두 `≥0.5` 비율로 설명하지만 VideoPhy-2는 평균과 `≥3/4/5` 비율을 계산합니다. **수정:** 헤더에 평가기별 지표 정의를 구분해 적으세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 4 MINOR)