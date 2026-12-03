- **MAJOR** — [utils_local/physical_aware/b1_list.py:20](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b1_list.py:20): `SPLIT=Debug LIMIT_SCENES=0`에서는 5개 scene의 반복 render를 15개 독립 scene으로 세어 B2 유의성을 과장합니다. 모두 양수이면 부호 검정 p가 `0.0625`에서 `0.000061`로 줄어듭니다. **수정:** Debug를 주 판정에서 제외하거나 반복 render를 원 scene 단위로 합치세요.

- **MAJOR** — [shells/common/physical_aware/B2.sh:63](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B2.sh:63): fingerprint가 같으면 JSON 내용 검증 없이 재실행을 건너뛰므로, 중단으로 비거나 손상된 `B2.json`·`B2_detail.json`도 완료로 처리할 수 있습니다. **수정:** JSON 파싱, 유효한 `verdict`, 필수 산출물의 완전성을 확인한 뒤 건너뛰세요.

- **MAJOR** — [utils_local/physical_aware/b1_coverage.py:102](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b1_coverage.py:102): condition 파일이 없으면 과거 coverage를 현재 `T`·`fps`·`window`·`thr`·`data_root`로 만든 것처럼 기록하고 재사용합니다. **수정:** 기존 조건을 검증할 수 없으면 재계산하거나 명시적으로 실패시키세요.

- **MINOR** — [utils_local/physical_aware/b1_coverage.py:115](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b1_coverage.py:115): 마지막 행이 개행 직전에 끊기면 유효 행으로 인정하지만, 다음 행을 그대로 붙여 두 결과가 손상되고 이후 재실행에서 재측정됩니다. **수정:** append 전에 파일 끝의 개행을 보장하세요.

- **MINOR** — [utils_local/physical_aware/b2_pairs.py:158](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b2_pairs.py:158), [utils_local/physical_aware/b2_compare.py:130](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b2_compare.py:130): coverage를 `(scene, pair)`만으로 연결하여, 같은 키의 video가 교체되면 남아 있는 과거 `in_window=1`이 현재 결과에 적용됩니다. **수정:** `possible`·`impossible` video ID까지 포함한 키로 연결하세요.

- **MINOR** — [shells/online/physical_aware/run_B1.sh:15](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B1.sh:15), [shells/online/physical_aware/run_B2.sh:15](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B2.sh:15): source하는 `_cfg.sh:15–16`이 `DRY_RUN=1`에서도 `mkdir`를 실행하며, fallback은 `workdir/` 밖의 `${HOME}/tmp`입니다. **수정:** 임시 경로를 `workdir/` 아래에 두고 디렉터리 생성에 `DRY_RUN` 가드를 적용하세요.

- **MINOR** — [shells/common/physical_aware/B2.sh:107](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B2.sh:107): `$P`·`$J`를 Python 문자열 리터럴에 삽입하여 경로에 `'`가 있으면 실패하고, 오류를 확인하지 않아 빈 판정도 저장됩니다. **수정:** 경로를 `sys.argv`로 전달하고 판정 추출 실패 시 종료하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 4 MINOR)