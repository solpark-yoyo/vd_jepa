- **MAJOR — [utils_local/motive/sel_import.py:55](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/sel_import.py:55)**: 현재 pool 영상은 선택 시점이 아닌 나중에 생성한 `ftwin_clips/_meta`와 비교하고, 선택에 영향을 준 query 영상은 검사하지 않아 바뀐 데이터에 옛 선택을 재사용할 수 있다. **수정:** 선택 시점의 pool·query 목록과 영상 지문을 저장하고 import 시 대조한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:365](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:365)**: VoE·V-JEPA·WMReward는 원본의 가운데 4초로 선택하지만 FT는 처음 구간을 학습하므로, 비교 arm이 학습하지 않을 움직임으로 데이터를 고를 수 있다. **수정:** 판정용 비교에는 동일한 FT 구간으로 점수를 내는 `*_ftwin` 경로를 사용한다.

- **MAJOR — [shells/online/exp_main/data_curation/vbench_all_arms.sh:87](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/vbench_all_arms.sh:87)**: `ARM_DIR_<arm>` 경로에서 data·FT key 추출이 실패하면 빈 값끼리 같다고 판정해 서로 다른 학습 조건을 한 표에 넣을 수 있다. **수정:** 필수 key가 비면 중단하고 실제 selection·train 메타데이터도 대조한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:430](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:430)**: FT의 gradient 합산 순서가 `--num_gpus`에 따라 달라져 같은 seed라도 수치와 최종 가중치가 달라지므로 GPU 수와 무관하게 결과가 같아야 한다는 규칙을 충족하지 않는다. **수정:** GPU 수에 독립적인 결정적 합산을 구현하고 서로 다른 N의 결과를 검증한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:326](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:326)**: 판정용 기본 실행도 caption keyword만으로 고른 미검수 query를 허용하므로 지정한 motion이 영상에 실제로 존재하는지 보장하지 않는다. [논문](https://arxiv.org/html/2601.08828)은 motion의 명확성과 물리적 타당성을 검수한 query를 사용한다. **수정:** 판정 실행에 검수된 `QUERY_FIXED`를 필수화하고 출처를 표에 기록한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:128](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:128)**: 기본 `FLOW_MODE=pair`는 인접한 두 프레임을 각각 추적하지만, [논문 §3.4의 식](https://arxiv.org/html/2601.08828)은 전체 영상의 AllTracker 출력에서 변위를 취한다. 논문 §2.1의 인접 프레임 설명과 해석상 모호함도 있다. **수정:** `track0`를 논문 식 기준 재현으로 실행하고 `pair`는 별도 ablation으로 보고한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:263](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:263)**: `run_check lists`는 적격 영상 집합의 fingerprint가 달라져도 `eligible_sha256`이 없으면 경고만 하므로, 목록 단계를 건너뛴 재개에서 이전 pool을 계속 사용할 수 있다. **수정:** 적격 집합 지문을 목록 생성 시 기록하고 불일치하면 중단한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:199](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:199)**: `DKEY`에 `OPENVID_ROOT`와 영상 집합 지문이 없어 같은 CSV·규모의 서로 다른 영상 집합이 결과 경로를 공유한다. **수정:** 데이터 원본과 내용 지문을 key에 포함하고 단계별 재개 전에 확인한다.

- **MAJOR — [shells/others/data_curation/motive_body.sh:217](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:217)**: `SEL_FROM`은 원본 `ftwin_clips/_meta`를 요구하지만 원본 기본 실행은 이를 만들지 않아 기본 절차로 만든 선택을 import할 수 없다. **수정:** 선택 시 필요한 원본 지문 manifest를 생성하거나 선행 단계를 자동 실행한다.

- **MINOR — [shells/others/data_curation/motive_body.sh:219](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:219)**: random 원본 경로를 `SEL_SEED`로 찾지만 선택 파일은 FT seed 경로에 저장되므로 두 seed가 다르면 정상 선택을 찾지 못한다. **수정:** 원본 FT seed로 경로를 찾고 `selection.json`의 선택 seed를 별도로 검증한다.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 1 MINOR)