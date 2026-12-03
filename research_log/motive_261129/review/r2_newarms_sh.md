- [motive_body.sh:325](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:325) — **MAJOR**: `STAGES=select`는 기존 `pool.npz`·`query.npz`를 현재 영상·latent·mask·모델과 대조하지 않아 입력 변경 후에도 오래된 influence로 선택할 수 있다. 수정: 선택 전에 현재 입력 지문을 검증하고 불일치하면 중단하거나 gradient를 재계산한다.

- [motive_body.sh:176](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:176) — **MAJOR**: `DKEY`에 영상 root와 적격 집합 지문이 없고, 후속 단계의 `run_check`는 적격 집합 변경을 경고만 하므로 이전 pool을 재사용하거나 다른 데이터셋이 같은 출력 경로에 충돌할 수 있다. 수정: 적격 집합 지문을 저장·검증하고 데이터 식별자를 출력 경로에 포함한다.

- [motive_body.sh:310](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:310) — **MAJOR**: VoE·V-JEPA와 WMReward는 원본 중앙 4초로 선택하지만 FT latent와 MOTIVE gradient는 시작 구간을 사용하므로 긴 영상에서는 선택한 동작과 학습한 동작이 다를 수 있다. 수정: 모든 arm의 선택과 FT에 같은 시간 구간을 사용하고 결과를 재계산한다.

- [motive_body.sh:310](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:310) — **MAJOR**: `voe` 추출은 valid 목록이 아닌 `POOL0` 전체를 처리하므로 valid에서 제외된 짧거나 손상된 영상에서 실패하면 같은 명령으로 재개해도 다시 막힐 수 있다. 수정: valid 목록을 사용하거나 실패 항목을 격리하고 유효 대상의 완전성을 검사한다.

- [motive_body.sh:112](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:112) — **MAJOR**: 기본 `FLOW_MODE=pair`는 AllTracker를 인접 2-frame 쌍마다 호출하므로 전체 영상에 대한 `A(v)` 출력을 사용하는 [논문 Eq. 12](https://arxiv.org/html/2601.08828)의 문자 그대로의 계산과 다르다. 논문에는 인접 frame flow라는 설명도 있어 해석은 모호하다. 수정: `pair`와 전체 영상 출력 기반 `track0`을 별도 실험으로 검증·보고한다.

- [motive_body.sh:122](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:122) — **MAJOR**: 판정용 기본 실행도 caption keyword만으로 고른 미검수 query를 허용해 목표 motion이 실제로 없는 영상으로 majority vote와 판정을 할 수 있다. 수정: 판정용 query의 동작을 영상으로 검수하고 검수된 `QUERY_FIXED`를 사용한다.

- [motive_body.sh:349](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:349) — **MAJOR**: FT의 GPU별 gradient 합산 순서가 `NUM_GPUS`에 따라 달라져 프로젝트가 요구한 GPU 수와 무관한 동일 결과가 보장되지 않는다. 수정: 고정 순서의 결정적 누적을 구현하거나 결과 동치 조건을 명시적으로 재정의한다.

- [table.py:149](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:149) — **MAJOR**: 독립 CLI에서 두 arm의 seed 개수만 같으면 ID나 순서가 달라도 짝지어 bootstrap하므로 CI와 판정이 달라질 수 있다. 수정: seed ID를 입력·검증하고 일치할 때만 짝 재표집한다.

- [motive_body.sh:79](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:79) — **MINOR**: 불러오는 runtime 설정이 기본적으로 `HOME` 아래 cache와 임시 디렉터리를 만들어 `workdir/` 밖에 쓴다. 수정: cache와 `TMPDIR`을 `workdir/` 아래로 지정한다.

- [table.py:289](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:289) — **MINOR**: 여러 FT seed의 실제 CI는 seed × video bootstrap인데 비교 문서는 seed 평균 후 video bootstrap이라고 기술한다. 수정: 실제 `ci_method`에 맞춰 문구를 출력한다.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 2 MINOR)