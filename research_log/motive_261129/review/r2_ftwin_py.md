- **MAJOR — [select.py:276](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:276)** — `hp_fp`에 `flow_mode`, tracker, VAE·text encoder, fps가 없어 서로 다른 조건으로 만든 pool·query gradient도 같은 조건으로 통과할 수 있다. **수정:** 공통 전처리·모델 지문을 gradient 메타데이터에 넣고 merge와 선택 시 대조한다.

- **MAJOR — [select.py:329](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:329)** — `motion_mag`는 영상 내용과 tracker·전처리 설정에 대한 `conf_fp`를 검증하지 않아 오래되거나 서로 다른 조건의 flow로 순위를 매길 수 있다. **수정:** 현재 영상과 요청 설정으로 각 flow의 `conf_fp`를 재계산해 대조한다.

- **MAJOR — [select.py:270](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:270)** — `motive`, `random`, `motion_mag`, `full`, `voe`의 fingerprint에 선택 규칙 버전이 없어 코드 수정 후 같은 명령으로 재개하면 이전 선택을 완료된 결과로 재사용한다. **수정:** 각 규칙과 관련 함수의 버전 또는 소스 해시를 fingerprint에 포함한다.

- **MAJOR — [motive_body.sh:118](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:118)** — 기본 `T_FIX=751`은 denoising trajectory의 중간점을 사용한다는 [논문 Appendix F.1](https://arxiv.org/html/2601.08828)과 다르며 gradient와 선택 결과를 바꾼다. **수정:** 논문 재현 설정의 기본값을 scheduler 중간점인 `T_FIX=mid`로 바꾸고 기존 결과는 별도 조건으로 유지한다.

- **MAJOR — [select.py:382](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:382)** — 기본 VoE·V-JEPA·WMReward arm은 원본 가운데 4초로 선택하지만 FT는 처음 81프레임을 학습하므로 선택한 장면과 학습 장면이 다를 수 있다. **수정:** 같은 장면을 비교하는 실험에 `--window ft`를 연결하고 기존 결과에는 구간 차이를 명시한다.

- **MAJOR — [ft_window.py:92](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/ft_window.py:92)** — 16fps·81프레임처럼 FT가 가능한 영상도 24fps 재표집 결과가 121프레임이면 거부해 `*_ftwin` 실험을 중단한다. **수정:** fps별로 일정한 점수 window 수를 만드는 끝 프레임 처리 규칙을 적용한다.

- **MAJOR — [ft_window.py:114](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/ft_window.py:114)** — 24fps·121프레임 영상은 FT에 필요한 인덱스 0–120을 모두 갖지만 `need=122`라 실패한다. **수정:** FT에 필요한 마지막 프레임까지 있는 입력을 허용하고 점수 window의 끝 처리 규칙을 명시한다.

- **MINOR — [wmreward_ftwin.py:47](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/wmreward_ftwin.py:47)** — 전체 FT 구간을 점수화한다는 설명과 달리 WMReward window는 122프레임 중 마지막 두 프레임을 사용하지 않는다. **수정:** 끝에 맞춘 window를 추가하고 조건 지문을 갱신하거나 실제 커버 범위를 실험 설명에 반영한다.

- **MINOR — [select.py:386](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:386)** — VoE·V-JEPA 입력 검증과 집계는 batch·진행 표시·중간 재개 없이 전체를 순회하며 `--num_gpus`도 받지 않아 프로젝트 단계 규칙과 다르다. **수정:** 결정적인 batch 처리, 진행 표시, 항목별 재개와 공통 인자를 추가한다.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)