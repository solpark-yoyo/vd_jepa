- [motive_body.sh:239](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:239) — **MAJOR** — `lists`를 생략한 재실행에서 적격 영상 집합이 바뀌어도 `run_check`는 경고만 하므로 오래된 pool·query를 계속 사용한다. **수정:** 적격 집합 fingerprint 불일치 시 중단하고 데이터 키에도 반영한다.

- [motive_body.sh:118](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:118) — **MAJOR** — 기본 `T_FIX=751`은 [논문 Appendix F.1](https://arxiv.org/html/2601.08828)의 denoising trajectory 중간점과 다르며 선택 순위도 달라질 수 있다. **수정:** 논문 재현 기본값을 `mid`로 바꾸고 `751`은 별도 실험으로 기록한다.

- [motive_body.sh:118](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:118) — **MAJOR** — 기본 `FLOW_MODE=pair`는 두 프레임씩 AllTracker를 호출하므로 [논문 식 12](https://arxiv.org/html/2601.08828)의 전체 clip 출력에서 변위를 추출하는 절차와 다르다. 논문 §2.1의 인접 프레임 설명과는 해석상 모호함이 있다. **수정:** `track0`과 `pair`를 별도 조건으로 비교하고 논문 재현 결과에 사용한 해석을 명시한다.

- [motive_body.sh:130](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:130) — **MAJOR** — 판정용 기본 실행에서도 query를 caption keyword만으로 골라 정적 장면이나 다른 의미의 영상이 섞일 수 있어, 명확하고 고립된 motion을 요구하는 [논문 query 조건](https://arxiv.org/html/2601.08828)과 다르다. **수정:** 판정 실행에는 영상 검수를 거친 `QUERY_FIXED`를 필수화하고 대체 query의 출처를 보고한다.

- [motive_body.sh:326](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:326) — **MAJOR** — 기본 `voe_surprise`·`wmreward`·`vjepa_feat`는 원본 가운데 4초로 선택하지만 FT는 시작 구간을 학습하므로 선택에 기여한 motion이 학습 구간에 없을 수 있다. **수정:** 주 비교에서 FT 구간으로 점수화한 `*_ftwin` 조건을 사용하거나 기존 조건을 별도 실험으로 한정한다.

- [motive_body.sh:385](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:385) — **MAJOR** — `--num_gpus`에 따라 gradient 합산 순서와 FSDP 분할이 달라져 프로젝트가 요구한 결과 동일성을 보장하지 않는다. **수정:** GPU 수와 무관한 결정적 합산을 구현하고 실제 GPU에서 결과와 resume 동치를 검증한다.

- [table.py:200](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:200) — **MINOR** — 부호 검정 `p`는 영상별 FT seed 평균으로 계산해 관측된 모델들에 조건부인데, seed 변동을 반영한 CI 옆에 그 한계 없이 표시한다. **수정:** `p`를 조건부 통계로 명시하거나 seed 계층을 반영한 검정으로 바꾼다.

- [db_compare.py:151](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_compare.py:151) — **MINOR** — resume fingerprint에 pool 영상의 존재 여부가 없어 영상이 삭제·복구되어도 이전 점수와 `n_missing`을 재사용한다. **수정:** 영상별 존재 여부를 fingerprint에 포함하거나 재개 전에 검증한다.

- [table.py:519](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/table.py:519) — **MINOR** — 같은 `--out_dir`에서 비교 쌍이나 arm을 제거하고 다시 실행하면 이전 `compare_*`와 `seed_table.*`이 남아 현재 결과처럼 보인다. **수정:** 요청하지 않은 이전 파생 파일을 제거하거나 결과를 새 디렉터리에 게시한다.

- [motive_body.sh:378](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:378) — **MINOR** — 세 `*_ftwin` 진입점은 기본적으로 flow를 계산하지 않으면서 DB 비교에 `--flow_dir`을 넘겨, 새 작업공간에서는 flow 통계가 모두 결측으로 끝난다. **수정:** 해당 arm에서도 flow 선행 계산을 활성화하거나 불완전한 flow 입력을 오류로 처리한다.

- [motive_body.sh:85](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:85) — **MINOR** — 공통 환경을 source할 때 기본 cache·임시 디렉터리를 `HOME` 또는 `/tmp`에 생성하므로 쓰기가 `workdir/` 밖으로 나간다. **수정:** 공통 환경 초기화 전에 cache와 `TMPDIR`을 `workdir/` 아래로 지정한다.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 5 MINOR)