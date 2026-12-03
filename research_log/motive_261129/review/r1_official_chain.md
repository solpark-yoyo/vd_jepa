- **MAJOR — [select.py:270](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:270)**: `STAGES=select`는 저장된 gradient와 flow의 현재 원본 영상·모델 지문을 재검증하지 않아 오래된 점수로 선택할 수 있다. **수정:** 선택 전에 현재 입력과 각 산출물의 지문을 대조한다.

- **MAJOR — [run_check.py:93](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/run_check.py:93)**: 새 `lists.json`에도 `eligible_sha256`이 없어 적격 영상 집합이 바뀌어도 경고만 하고 옛 목록을 사용한다. **수정:** 적격 집합의 해시를 저장하고 불일치 시 중단한다.

- **MAJOR — [motive_body.sh:128](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:128)**: 기본 `FLOW_MODE=pair`는 인접 두 프레임을 각각 추론하므로 전체 영상의 AllTracker 출력에서 변위를 취하는 [논문 §3.4의 식](https://arxiv.org/html/2601.08828) 및 설계 메모의 `track0` 해석과 다르다. 논문의 프레임 간 변위 설명에는 해석 여지도 있다. **수정:** `track0`을 논문식 재현으로 별도 실행하고 두 해석을 명시해 비교한다.

- **MAJOR — [lists.py:157](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/lists.py:157)**: 기본 query는 caption 키워드만으로 선택해 실제 동작을 검수하지 않으므로 오탐이 투표와 판정에 영향을 줄 수 있다. **수정:** 판정 실행에는 영상 검수된 `QUERY_FIXED`를 사용하고 논문 query의 대체임을 표에 기록한다.

- **MAJOR — [finetune.py:637](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:637)**: GPU 수에 따라 gradient 합산 순서와 수치 결과가 달라질 수 있어 `--num_gpus N`과 무관하게 결과가 같아야 한다는 규칙을 충족하지 않는다. **수정:** GPU 수와 무관한 결정적 합산을 구현하고 N별 최종 결과 동치를 검증한다.

- **MAJOR — [motive_official_chain_261203.sh:47](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:47)**: `base`는 `gen`을 건너뛰므로 기존 공식 크기 영상과 captions가 없는 새 실행은 평가 단계에서 실패한다. **수정:** `base`에도 `gen`을 실행하거나 해당 산출물을 명시적으로 사전 검증한다.

- **MAJOR — [motive_official_chain_261203.sh:49](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:49)**: 외부 `DETACH=1`이 자식에게 전달되면 몸통이 백그라운드 실행 직후 성공을 반환해 실제 완료 전에 arm을 완료 처리한다. **수정:** 자식 실행에 `DETACH=0`을 고정하고 실제 종료 코드를 기다린다.

- **MAJOR — [motive_official_chain_261203.sh:58](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:58)**: 재시작 때 이전 `.done.<arm>`은 남고 worker의 `wait` 결과는 검사하지 않아 worker가 비정상 종료해도 오래된 완료 표시로 표를 만들 수 있다. **수정:** 이번 실행의 완료 표시를 새로 만들고 각 worker의 종료 코드를 검사한다.

- **MAJOR — [motive_official_chain_261203.sh:77](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:77)**: 누적 로그의 이전 `[Done]`도 선행 작업 완료로 인정하므로 현재 작업의 실패나 미완료를 놓칠 수 있다. **수정:** 해당 실행에 고유한 완료 기록과 종료 상태를 확인한다.

- **MAJOR — [run_all.sh:16](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/run_all.sh:16)**: `SEL_FROM=352x640`만 지정하면 wrapper의 기본 `STAGES`와 `full_ft`가 몸통의 `SEL_FROM` 제약과 충돌해 즉시 중단된다. **수정:** `SEL_FROM`에 맞는 기본 단계와 arm 목록을 설정한다.

- **MAJOR — [motive_official_chain_261203.sh:14](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:14)**: `CHAIN_LOG`에 임의 경로를 지정하면 로그와 state를 `workdir/` 밖에 쓸 수 있다. **수정:** 실제 출력 경로가 `workdir/` 아래인지 검증한다.

- **MINOR — [motive_official_chain_261203.sh:15](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/_launch/motive_official_chain_261203.sh:15)**: `DRY_RUN=1`이어도 chain은 state·lock·로그와 완료 표시를 쓴다. **수정:** dry-run에서는 chain 자체의 모든 쓰기를 생략한다.

- **MINOR — [motive_body.sh:199](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:199)**: `DKEY`에 `OPENVID_ROOT`와 적격 집합 지문이 없어 다른 영상 집합이 같은 출력 경로를 공유한다. **수정:** 데이터 원본과 적격 집합 지문을 출력 key에 포함한다.

- **MINOR — [motive_body.sh:239](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:239)**: detached 실행 로그 경로에 실험 규모와 설정이 없어 서로 다른 실행의 로그가 한 파일에 합쳐진다. **수정:** 로그 경로에도 설정 지문을 넣는다.

VERDICT: REVISE (0 CRITICAL, 11 MAJOR, 3 MINOR)