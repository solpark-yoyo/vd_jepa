- **CRITICAL** — [motive_body.sh:200](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/data_curation/motive_body.sh:200): 두 `latents valid` 호출에 필수 `--ckpt`, `--video_root`가 없어 기본 파이프라인이 중단된다. **수정:** 두 호출에 필수 인자와 현재 `T`, `fps`, `H`, `W`를 전달한다.

- **MAJOR** — [select.py:130](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:130): 영 gradient의 정의되지 않은 cosine을 0으로 취급해 음수 influence보다 높은 표를 받거나 영 query가 투표에 기여하지 않을 수 있다. [논문 Eq. 17](https://arxiv.org/html/2601.08828)은 정규화된 gradient를 사용한다. **수정:** 영 gradient를 검출해 해당 clip을 재추출하거나 명시적으로 제외하고 유효 query 수를 검증한다.

- **MAJOR** — [lists.py:157](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/lists.py:157): 기본 query는 caption 키워드만으로 선택하므로 실제 목표 motion이 없는 영상도 포함될 수 있으며, 논문의 검수된 생성 query와 다르다. **수정:** 영상 검수를 거친 `--query_fixed`를 본 실험에 사용하고 논문과의 차이를 결과에 명시한다.

- **MAJOR** — [select.py:111](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:111): `lists.json.short`에 pool 부족만 기록돼도 모든 query 유형의 개수 검증을 건너뛰므로, `valid` 단계에서 추가로 빠진 query가 있어도 불균형한 다수결을 수행한다. **수정:** 유형별 예상 개수와 valid 후 실제 개수를 각각 비교해 추가 손실을 막는다.

- **MAJOR** — [finetune.py:535](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:535): `done.json`의 설정만 같으면 최종 가중치가 삭제되거나 손상됐어도 완료로 처리해 재개를 건너뛴다. **수정:** 완료 표시에 최종 산출물의 해시를 기록하고 재개 시 존재와 무결성을 확인한다.

- **MAJOR** — [db_compare.py:166](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_compare.py:166): 새 JSON을 기존 Markdown보다 먼저 교체하므로 그 사이 중단되면 다음 실행이 새 fingerprint와 오래된 표를 완료된 결과로 인정한다. **수정:** Markdown을 먼저 교체하고 그 해시를 포함한 JSON 완료 표시를 마지막에 쓴다.

- **MAJOR** — [db_compare.py:61](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_compare.py:61): 중복 `video`의 첫 CSV 행을 사용하지만 `lists.py`는 조건을 통과한 첫 행을 사용하므로, 앞선 행이 길이 조건에서 탈락한 경우 다른 행의 점수를 집계한다. **수정:** 목록 생성과 동일한 행 선택 규칙을 적용하거나 선택된 원본 행의 점수를 목록에 보존한다.

- **MAJOR** — [lists.py:246](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/lists.py:246), [select.py:235](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:235), [finetune.py:565](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:565), [db_compare.py:165](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_compare.py:165): 출력 경로를 제한하지 않아 직접 호출 시 결과를 `workdir/` 밖에 쓸 수 있다. **수정:** 실제 경로와 심볼릭 링크를 확인해 결과와 노트가 지정된 루트 안에만 기록되도록 검증한다.

- **MINOR** — [select.py:135](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:135): pool에 없는 gradient 행도 `zero_ids` 개수에 포함돼 전체 영 gradient 판정과 기록이 틀릴 수 있다. **수정:** pool 순서로 필터링한 뒤 영 행을 다시 계산하거나 ID 집합의 완전한 일치를 강제한다.

VERDICT: REVISE (1 CRITICAL, 7 MAJOR, 1 MINOR)