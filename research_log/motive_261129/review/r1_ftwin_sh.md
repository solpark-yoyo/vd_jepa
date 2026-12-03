- [motive_body.sh:239](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:239) — **MAJOR**: `STAGES`로 `lists`를 건너뛰면 적격 영상 집합이 바뀌어도 `run_check`는 경고만 하고 기존 목록을 사용해 다른 pool의 결과를 재사용할 수 있다. **수정:** 적격 집합 지문 불일치 시 중단하고, 그 지문과 `OPENVID_ROOT`를 `DKEY`에 포함한다.

- [motive_body.sh:385](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:385) — **MAJOR**: `--num_gpus`에 따라 gradient 합산 순서와 학습 결과가 달라져 GPU 수와 무관하게 결과가 같아야 한다는 규칙을 충족하지 못한다. **수정:** GPU 수와 무관한 결정적 합산을 구현하고 N별 가중치·생성 결과를 검증한다.

- [motive_body.sh:327](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:327) — **MAJOR**: 기본 VoE·V-JEPA·WMReward 선택은 가운데 4초를 점수화하지만 FT와 MOTIVE는 시작 구간을 사용하므로 비교에 선택 방법과 영상 구간의 차이가 함께 섞인다. **수정:** 주 비교의 모든 arm이 같은 시간 구간을 사용하도록 맞춘다.

- [motive_body.sh:130](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:130) — **MAJOR**: 판정용 기본 실행도 미검수 caption keyword query를 허용하므로 실제 motion 유형이 잘못 분류될 수 있으며, 명확하고 독립적인 motion을 고른 [논문 §4.1](https://arxiv.org/html/2601.08828)의 query 조건과 다르다. **수정:** 판정용 실행에는 영상 검수된 `QUERY_FIXED`를 필수로 하고 대체 query 사용을 결과에 명시한다.

- [motive_body.sh:118](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:118) — **MAJOR**: 기본 `FLOW_MODE=pair`는 인접 두 frame의 역방향 flow를 쓰며, 전체 영상에 AllTracker를 적용한 출력을 사용하는 것으로 읽히는 [논문 식 12](https://arxiv.org/html/2601.08828)의 mask와 다르다. 논문 §2.1의 인접 frame 설명과는 해석상 모호성이 있다. **수정:** `track0`과 `pair`를 별도 실험으로 보고하고 논문 식에 대응하는 설정을 명시한다.

- [table.py:215](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:215) — **MAJOR**: 모든 arm의 manifest와 점수가 같은 부분집합이면 선언된 `vpfirst50` 등의 평가 수보다 적어도 CI와 판정을 출력한다. **수정:** 기대 prompt 목록과 영상 수를 전달받아 각 manifest가 정확히 일치할 때만 판정한다.

- [voe_ftwin.sh:14](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/ours/voe_ftwin.sh:14), [wmreward_ftwin.sh:14](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/baselines/wmreward_ftwin.sh:14), [vjepa_feat_ftwin.sh:14](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/baselines/vjepa_feat_ftwin.sh:14) — **MAJOR**: `ARMS`로 여러 arm을 지정해도 기본 `STAGES`는 단일 arm용이어서, 예를 들어 `motive`에 필요한 `flow grads`가 빠진다. **수정:** 지정된 arm들의 선행 단계 합집합을 구성하거나 지원하지 않는 조합을 거부한다.

- [db_compare.py:150](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_compare.py:150) — **MAJOR**: 재개 지문에 원본 영상의 존재 상태가 없어 영상이 삭제·복구되어 OpenVid 점수의 결측 여부가 바뀌어도 이전 통계를 완료된 결과로 건너뛴다. **수정:** pool 영상의 존재 상태 또는 실제로 선택된 OpenVid 행의 지문을 포함한다.

- [motive_body.sh:336](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:336) — **MAJOR**: `lists`가 허용하는 하위 폴더 영상은 `ft_window`의 `video == id + ".mp4"` 검사에 걸려 세 `*_ftwin` 실행이 중단된다. **수정:** 원본 상대 경로와 생성 clip 경로를 별도로 관리하고 목록을 변환한다.

- [voe_ftwin.sh:4](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/ours/voe_ftwin.sh:4), [wmreward_ftwin.sh:4](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/baselines/wmreward_ftwin.sh:4), [vjepa_feat_ftwin.sh:4](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/baselines/vjepa_feat_ftwin.sh:4) — **MINOR**: “선택 구간 = 학습 구간”이라는 설명과 달리 VoE·V-JEPA는 약 4.5초까지만, WMReward도 마지막 두 24fps frame을 제외하고 점수화한다. **수정:** 실제 사용 구간을 헤더에 명시하거나 끝 구간을 포함하는 window를 추가한다.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 1 MINOR)