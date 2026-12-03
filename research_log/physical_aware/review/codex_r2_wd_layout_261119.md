- **MAJOR** — `utils_local/common/wd_layout.py:139`, `shells/_paths.sh:104`: `vp10` 영상의 VideoPhy-2 평가와 공식 `vp2_10` 평가가 같은 `eval/physical_aware/videophy2/10`에 저장되어 서로 덮어쓸 수 있습니다. **수정:** 평가 경로에 prompt 묶음을 구분하거나 비공식 교차 평가를 거부하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:133`: `generation.txt`가 없으면 조건 일치로 처리하여 다른 seed·해상도의 결과도 요청한 `setting`의 표에 들어갑니다. **수정:** 파일을 필수로 요구하거나 실제 생성 설정·영상 seed로 일치를 검증하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:112`: `captions.csv`를 우선 반환하므로 더 긴 `gen/list.csv`가 있어도 부분 평가가 통과하며, 두 목록이 모두 없어도 통과합니다. **수정:** 생성 목록을 필수로 확보하고 생성·caption·평가 목록의 영상 집합을 모두 대조하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:293`: VideoPhy-2·PhyGenBench의 생성 설정이 없거나 `{}`여도 `None`·빈 값끼리 같다고 인정합니다. 메모리 재현에서도 통과했습니다. **수정:** 추가 benchmark에도 backbone별 필수 생성 설정 검사를 적용하세요.
- **MAJOR** — `utils_local/physical_aware/b14_report.py:371`: PhyGenBench는 영상 이름만 비교하고, 평가기 지문도 없어도 허용하여 caption이 다른 평가를 같은 조건으로 인정합니다. **수정:** `(video, caption)`을 대조하고 비어 있지 않은 평가기 지문을 필수로 비교하세요.
- **MAJOR** — `shells/others/physical_aware/_make_table.sh:23`: offline CogVideoX의 `SMOKE=1` 학습 method는 `_s2` setting을 쓰지만 표의 기본 setting에는 접미사가 없어 `generation.txt` 불일치로 실패합니다. **수정:** 생성·표 작성에서 NFE를 포함한 setting 규칙을 통일하세요.
- **MAJOR** — `shells/_paths.sh:124`: setting 검증 전에 `wd_guard_generation`이 기록하므로 `../../../research_log/probe_seed42` 같은 잘못된 입력도 `workdir/` 밖 쓰기를 먼저 시도합니다. **수정:** setting과 실제 출력 경계 검증을 모든 쓰기보다 먼저 수행하세요.
- **MINOR** — `shells/others/physical_aware/_gpu_pool.sh:17`: 기본 실행에서 FIFO와 작업 종료 기록을 `${HOME}/tmp/gpu_pool.*`에 생성하여 `workdir/` 밖에 기록합니다. **수정:** `POOL_DIR`을 해당 실행의 `workdir/` 아래에 생성하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 1 MINOR)