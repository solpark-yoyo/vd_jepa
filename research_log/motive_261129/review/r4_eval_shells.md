- [shells/online/exp_main/data_curation/ours/motive.sh:6](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/ours/motive.sh:6) — **MAJOR** — 헤더는 `full_ft`와의 차이가 작은 것도 판정 조건으로 적지만, [table.py:253](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:253)의 결합 판정은 `full_ft`를 제외한다. 수정: 헤더와 계산 규칙을 통일하고, 동등성이나 비열등성을 판정하려면 허용 한계를 정해 검정한다.

- [utils_local/motive/run_check.py:89](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/run_check.py:89) — **MAJOR** — 현재 `lists.py`가 `eligible_sha256`을 기록하지 않아 적격 영상 집합의 fingerprint가 달라도 경고만 하고 기존 pool·query를 재사용한다. 수정: fingerprint 불일치 시 중단하고 적격 집합 지문을 기록·검증한다.

- [shells/others/data_curation/motive_body.sh:258](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:258) — **MAJOR** — `valid`가 프레임 부족 영상을 제거한 뒤 pool 크기와 motion 유형별 query 수를 다시 검사하지 않아, 지정 규모보다 작은 목록으로 선택과 판정을 계속할 수 있다. 수정: 유효화 후 수량을 검증하고 부족하면 후보를 보충하거나 중단한다.

- [shells/others/data_curation/motive_body.sh:307](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:307) — **MAJOR** — FT의 gradient 축약 순서는 `--num_gpus`에 따라 달라져 같은 seed라도 가중치가 달라질 수 있으므로 GPU 수에 무관하게 결과가 같아야 한다는 규칙을 충족하지 못한다. 수정: GPU 수와 무관한 결정적 축약을 구현하고 서로 다른 N의 최종 결과를 검증한다.

- [utils_local/motive/table.py:124](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:124) — **MAJOR** — FT seed를 평균한 뒤 영상만 bootstrap하므로 CI와 판정에 학습 seed 간 변동이 반영되지 않는다. 수정: seed와 영상을 함께 고려하는 짝 bootstrap을 사용하거나 판정을 관측된 seed에 대한 조건부 결과로 명시한다.

- [utils_local/motive/dynamic_degree.py:175](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/dynamic_degree.py:175), [table.py:359](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:359), [vp2_retry.py:43](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/vp2_retry.py:43), [gen_ft.py:33](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/gen_ft.py:33) — **MAJOR** — 직접 호출할 때 출력·기록 경로와 `GEN_FT_SHA_CACHE`를 통해 `workdir/` 밖에 파일을 쓰거나 CSV를 수정할 수 있다. 수정: 각 쓰기 전에 realpath가 `workdir/` 아래인지 검증한다.

- [shells/others/data_curation/motive_body.sh:98](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:98) — **MAJOR** — 기본 `FLOW_MODE=pair`는 전체 clip의 AllTracker 출력에서 변위를 취하는 [논문 §3.4의 식](https://arxiv.org/html/2601.08828) 및 설계 메모의 `track0` 해석과 다르며, 논문 §2.1의 인접 프레임 설명과는 해석이 충돌한다. 수정: 두 해석을 별도 실험으로 실행·보고하고 기본 결과를 논문 식의 확정적 재현으로 취급하지 않는다.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 0 MINOR)