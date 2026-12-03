- `utils_local/motive/sel_import.py:61` — **MAJOR** — pool CSV와 ID만 확인하므로 선정 당시와 영상 내용이 달라도 과거 선택을 새 영상에 적용한다. 선정 당시와 현재 영상의 콘텐츠 해시를 비교해 불일치 시 중단하라.

- `shells/others/data_curation/motive_body.sh:215` — **MAJOR** — `SEL_FROM=352x640`에서 `MIN_SECONDS`를 바꿔도 기본 최소 길이의 원본 pool을 읽어 지정한 적격 조건을 무시한다. 원본 pool의 최소 길이를 검증하고 조건이 다르면 중단하라.

- `shells/others/data_curation/motive_body.sh:359` — **MAJOR** — VoE·WMReward·V-JEPA는 clip 가운데 4초를, FT와 MOTIVE는 시작 구간을 사용해 선택법 비교에 시간 구간 차이가 섞인다. 판정에 쓰는 모든 arm의 점수 구간과 FT 구간을 맞춰라.

- `shells/others/data_curation/motive_body.sh:262` — **MAJOR** — `need_lists`의 검사에서 적격 영상 집합 변경은 경고만 하므로 일부 단계만 재실행하면 오래된 pool·query로 계속할 수 있다. 목록 생성 시 적격 집합 해시를 저장하고 불일치 시 중단하라.

- `shells/online/exp_main/data_curation/vbench_all_arms.sh:87` — **MAJOR** — data key 비교가 `fps=` 뒤의 `/min=`을 버려 최소 영상 길이와 pool이 다른 arm을 같은 표에 넣을 수 있다. 전체 data key와 실제 pool 지문을 비교하라.

- `utils_local/motive/sel_import.py:70` — **MAJOR** — 복사 중 `sel_import.json`을 쓰기 전에 중단되면 부분 파일 때문에 같은 명령으로 재개할 수 없다. 부분 파일을 해시 검증해 복구하거나 디렉터리 단위로 원자적으로 설치하라.

- `shells/others/data_curation/motive_body.sh:223` — **MAJOR** — 결과 경로와 생성 지문에 `GEN_BATCH`가 없는데 batch 크기가 바뀌면 같은 seed의 영상도 달라져 기존 영상과 섞일 수 있다. `GEN_BATCH`를 결과 key와 생성 지문에 포함하고 불일치 시 중단하라.

- `shells/others/data_curation/motive_body.sh:423` — **MAJOR** — 분산 FT는 `NUM_GPUS`에 따라 gradient 합산 순서가 바뀌어 프로젝트의 GPU 수 무관 결과 규칙을 보장하지 않는다. GPU 수와 무관한 고정 순서의 재현 가능한 reduction을 사용하라.

- `shells/others/data_curation/motive_body.sh:128` — **MAJOR** — 기본 `T_FIX=751`은 논문이 지정한 denoising trajectory 중간점과 다르며, 이 구현의 `mid`는 약 833이다. 논문 재현 설정에는 `T_FIX=mid`를 사용하라. [논문 Appendix F.1](https://arxiv.org/html/2601.08828)

- `shells/others/data_curation/motive_body.sh:128` — **MAJOR** — 기본 `FLOW_MODE=pair`는 인접 프레임 쌍을 각각 추적하며, 논문 식 12의 전체 clip에 대한 AllTracker 출력 사용과 다르다. 논문의 서술에는 인접 프레임 flow라는 해석도 있으므로 두 구현을 별도 실험으로 명시하고 비교하라. [논문 §2.1·§3.4](https://arxiv.org/html/2601.08828)

- `shells/others/data_curation/motive_body.sh:140` — **MAJOR** — 판정 실행에서도 영상 검수 없이 caption keyword로 고른 query를 허용해 의도한 motion 유형과 다른 clip이 attribution에 들어갈 수 있다. 판정 실행에는 영상과 motion 유형을 검수한 `QUERY_FIXED`를 요구하라.

- `shells/online/exp_main/data_curation/vbench_all_arms.sh:32` — **MINOR** — 공통 초기화가 `~/.cache`와 `~/tmp`를 만들 수 있으며 `motive_body.sh`도 같은 경로를 사용한다. 캐시와 임시 폴더를 `workdir/` 아래로 지정하라.

- `shells/online/exp_main/data_curation/vbench_all_arms.sh:112` — **MINOR** — 가중치 검사 실패를 출력만 하고 계속해 평가할 arm이 없으면 종료 코드 0을 반환할 수 있다. 검사 실패 시 즉시 오류로 종료하라.

- `shells/others/data_curation/motive_body.sh:217` — **MINOR** — `SEL_SEED`를 random 외 arm의 원본 경로에도 적용해 해당 seed의 선택만 있을 때 가져오기가 실패할 수 있다. random에만 `SEL_SEED`를 적용하라.

VERDICT: REVISE (0 CRITICAL, 11 MAJOR, 3 MINOR)