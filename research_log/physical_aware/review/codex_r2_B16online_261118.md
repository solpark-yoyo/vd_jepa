- **MAJOR** — [run_B16.sh:114](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:114): 단계 사이 잠금을 놓아도 `GPU_MARK`가 유지되어, 그 사이 다른 GPU 작업이 끝나면 `--quick 1`로 30분 대기를 건너뜁니다. **수정:** 잠금 재획득 시 연속 유휴 30분을 다시 확인하거나 잠금과 유휴 감시를 계속 유지하세요.

- **MAJOR** — [b16_online.py:121](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/b16_online.py:121): B15의 `captions.csv` 자체를 정답 목록으로 삼아, 10개 중 1개만 남긴 재사용 결과도 통과합니다(`gen_conf`에도 선택 목록·`limit`이 없음). **수정:** `${EP}`에서 기대하는 10개 video·caption을 구성해 모든 행과 정확히 대조하세요.

- **MAJOR** — [run_B16.sh:74](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:74): VJS 측정 완료 후 첫 학습 전에 원본 영상이 교체되면, CSV 해시 기반 `RW_DIR`가 그대로여서 새 latent에 이전 영상의 reward를 적용할 수 있습니다. **수정:** 원본 clip 내용 지문을 측정 캐시에 저장하고 재개 시 달라지면 중단하세요.

- **MAJOR** — [run_B16.sh:243](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:243): `flock`은 GPU 호출만 보호하므로 중복 실행 시 다른 실행의 chunk 평가가 CSV를 5개짜리로 갱신하는 동안 표가 이를 읽거나, 공통 `.tmp` 저장이 충돌할 수 있습니다. **수정:** setting별 잠금으로 조건 검사부터 평가·표·최종 저장까지 직렬화하세요.

- **MAJOR** — [run_B16.sh:77](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:77): 현재 Bash 5.0에서 `<<<`는 `DRY_RUN`에도 임시 파일 생성을 시도하며, 실패하면 arm 4개를 모두 생략하고도 종료 코드 0을 반환합니다. **수정:** 임시 파일 없는 파싱으로 바꾸고 실패·빈 배열을 거부하며, 테스트에서도 4개 arm 출력을 검증하세요.

- **MINOR** — [b16_online.py:136](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/b16_online.py:136): 점수의 유한성만 검사해 `sa=99`, `pc=-99`도 통과하고 표의 임계값 계산에 들어갑니다. **수정:** `videophy_eval.RANGE[bench]`로 SA·PC 범위까지 검증하세요.

- **MINOR** — [run_B16.sh:107](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:107): 실행 상태 표시를 `${TMPDIR:-/tmp}`에, 기본 GPU lock을 `${HOME}/tmp`에 기록하여 지정된 출력 영역 밖에 씁니다. **수정:** 실행 상태와 공유 lock의 저장 위치를 `workdir/` 아래로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 2 MINOR)