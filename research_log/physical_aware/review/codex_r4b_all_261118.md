- **MAJOR** — `shells/offline/main_results/physical_aware/run_all_cogvideox.sh:15`: `base`와 `vjs_rw_temporal`이 같은 latent 폴더의 `.pt.tmp`·manifest를 동시에 갱신하여 파일 손상·누락이 발생할 수 있음. **수정:** 공용 prep을 한 번 완료한 뒤 병렬 학습하거나 캐시 단위 lock 적용.
- **MAJOR** — `shells/others/physical_aware/cog_method.sh:31`: `RW` 경로에 원본 영상 지문이 없어, 같은 경로의 영상을 교체하면 이전 VJS로 가중치·negative split을 계산함. **수정:** 영상 내용 지문을 캐시 키에 포함하고 변경 시 재측정.
- **MAJOR** — `shells/others/physical_aware/_gpu_pool.sh:15`: 중단 trap이 worker 셸만 종료하여 하위 학습 프로세스가 살아남음; 모의 실행에서도 재현됨. **수정:** 작업별 process group 전체를 종료하고 종료 완료까지 대기.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:312`: 기본 `B16_VP2=1`에서 VideoPhy 344개 영상·caption을 그대로 VideoPhy-2에 평가하므로 공식 590개 benchmark 결과와 비교할 수 없음. **수정:** VideoPhy-2 전용 prompt로 별도 생성·평가하고 setting 분리.
- **MAJOR** — `shells/others/physical_aware/bench_all.sh:22`: CogVideoX 생성에 적용한 `H/W/T`를 무시하고 `GEN_H/GEN_W/GEN_T`만 읽어, 다른 setting의 기존 method를 평가하거나 새 결과를 찾지 못함. **수정:** method 실행과 동일한 해상도 변수 해석 사용.
- **MAJOR** — `shells/others/physical_aware/bench_all.sh:29`: `SMOKE=1`의 B16 결과는 `_s2` setting인데 검색에는 접미사가 없어 `base`·`videorepa` 등의 후속 평가가 실패하거나 누락됨. **수정:** 생성 step을 포함한 setting 조립을 생산자·소비자에서 공유.
- **MAJOR** — `shells/others/physical_aware/_make_table.sh:24`: `SETTING=…_480x720x49_s2`를 주면 해상도를 `s2`로 추출하여 `vp2_1_seed42_s2` 등 잘못된 폴더를 조회함; 모의 실행에서 재현됨. **수정:** 해상도와 생성 step 접미사를 구분해서 파싱.
- **MAJOR** — `shells/offline/main_results/physical_aware/run_main_wan21.sh:13`: 안내된 `ONLY=base`를 무시하고 전체 method와 VJS 준비를 실행함. **수정:** `METHODS`·표 행에 `ONLY`를 적용하고 선택 method에 필요한 준비만 실행.
- **MAJOR** — `shells/offline/main_results/physical_aware/run_all_wan21.sh:15`: `ONLY=vjs_infonce` 또는 `vjs_infonce_temporal`이면 선행 latent·VJS 준비도 제외되어 새 작업 폴더에서 실행이 실패함. **수정:** 선행 데이터 준비를 method 선택 필터와 분리.
- **MAJOR** — `shells/others/physical_aware/cog_method.sh:11`, `bench_all.sh:11`, `physvid.sh:11`: preflight는 image Python·`CONDA_ROOT`를 반영하지만 실제 실행은 `~/anaconda3`를 고정 사용하여, 점검을 통과한 환경에서도 실패하거나 다른 환경으로 실행됨. **수정:** preflight와 실행 모두 동일한 Python 선택 함수 사용.
- **MAJOR** — `shells/offline/main_results/physical_aware/run_main_wan21.sh:15`: 호출되는 `B9.sh:51,178`이 생성 latent를 `datasets/physical_aware/aux_latents/`에 기록하여 결과의 `workdir/` 규칙을 위반함. **수정:** 캐시를 `workdir/<ckpt>/_data/`로 옮기고 B18 읽기 경로도 함께 변경.
- **MINOR** — `shells/offline/main_results/physical_aware/preflight_official.sh:76`: 아무 snapshot에 가중치 하나만 있어도 통과하지만 실제 PhyGenBench는 고정 revision과 `refs/main`을 요구함. **수정:** 실제 평가기의 revision·필수 파일·shard 검증을 재사용.
- **MINOR** — `shells/others/physical_aware/cog_method.sh:34`, `bench_all.sh:31`, `physvid.sh:26`: 서로 다른 GPU 작업도 기본 `gpu4090.lock` 하나를 공유하여 offline pool의 GPU 단계가 직렬화됨. **수정:** offline에서는 GPU별 lock을 사용하거나 pool이 자원 관리를 담당하도록 변경.
- **MINOR** — `shells/others/physical_aware/_gpu_pool.sh:12`, `physvid.sh:9`: FIFO·lock·PhysVid 작업공간이 기본적으로 `~/tmp`에 생성되어 지정 출력 영역 밖에 기록됨. **수정:** 임시 작업공간과 lock의 기본 경로를 `workdir/` 아래로 지정.

VERDICT: REVISE (0 CRITICAL, 11 MAJOR, 3 MINOR)