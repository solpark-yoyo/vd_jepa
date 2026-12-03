- [shells/online/exp_main/data_curation/vbench_all_arms.sh:63](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/vbench_all_arms.sh:63) — **MAJOR** — arm을 독립적으로 찾으므로 pool 규모·데이터·선택 비율·FT 설정이 서로 다른 실험도 같은 표에서 비교합니다. 수정: pool 지문과 공통 학습 조건을 arm 간 검증하고 의도된 `full_ft` 차이만 허용하세요.

- [utils_local/motive/vbench_eval.py:263](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_eval.py:263) — **MAJOR** — AMT의 NaN/inf 출력이 공식 코드의 `uint8` 변환을 거치면 유한한 `motion_smoothness` 점수로 저장될 수 있습니다. 수정: `imgt_pred`를 정수로 변환하기 전에 유한성을 검사하세요.

- [utils_local/motive/vbench_eval.py:375](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_eval.py:375) — **MAJOR** — `count_num=0`인 짧은 영상의 기존 Dynamic Degree 기록을 재사용하면 정지 영상을 동적으로 판정할 수 있지만 직접 계산 경로는 이를 거부합니다. 수정: 재사용 기록에도 `count_num >= 1` 검사를 적용하세요.

- [utils_local/motive/vbench_eval.py:581](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_eval.py:581) — **MAJOR** — 영상별 점수와 평가 조건 파일을 따로 교체하므로 중간에 중단되면 새 점수에 이전 조건이 붙고 표의 조건 검사를 통과할 수 있습니다. 수정: 산출물을 동일한 세대 지문으로 묶고 표에서 지문을 검증하세요.

- [utils_local/motive/vbench_eval.py:473](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_eval.py:473) — **MAJOR** — 재개 지문에 점수 계산을 감싼 `vbench_eval.py` 구현이 빠져 있어 wrapper를 수정해도 이전 점수를 건너뜁니다. 수정: 실제 wrapper 코드 지문 또는 변경마다 갱신되는 평가 버전을 조건에 포함하세요.

- [shells/online/exp_main/data_curation/vbench_all_arms.sh:79](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/vbench_all_arms.sh:79) — **MAJOR** — `DIMS`가 달라도 평가 출력 폴더가 같아 일부 차원만 재평가하면 기존 6차원 결과 파일을 덮어씁니다. 수정: `DIMS`를 포함한 평가 조건별로 출력 폴더를 분리하세요.

- [utils_local/motive/vbench_eval.py:117](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_eval.py:117) — **MAJOR** — `content_sha`는 일반 실행에서도 `MOTIVE_ALLOW_OUTSIDE=1`이면 `MOTIVE_SHA_CACHE`로 지정한 `workdir/` 밖에 캐시를 씁니다. 수정: 테스트 예외를 테스트 프로세스로 제한하고 일반 실행의 캐시 경로를 `workdir/` 아래로 강제하세요.

- [utils_local/motive/vbench_table.py:110](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_table.py:110) — **MINOR** — 영상 길이가 다르면 subject·background의 단순 영상 평균이 공식 VBench의 프레임 가중 집계와 달라 [MOTIVE Table 1](https://arxiv.org/html/2601.08828)의 지표와 집계 방식이 달라집니다. 수정: `(n_frames - 1)` 가중 평균과 그에 맞는 bootstrap을 사용하세요.

- [utils_local/motive/vbench_table.py:36](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vbench_table.py:36) — **MINOR** — 실제 입력을 검증하지 않고 선택 비율 10%, VideoPhy 앞 50개 prompt와 FT 설명을 표에 단정합니다. 수정: 생성·선정·학습 메타데이터에서 값을 읽고 확인할 수 없는 값은 미상으로 표시하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)