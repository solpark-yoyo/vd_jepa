- **MAJOR** `utils_local/physbench/phygenbench_eval.py:317` — 구 wrapper 해시만 확인해 이후 평가 코드가 바뀌어도 구 점수를 새 코드의 결과로 재사용할 수 있습니다. 수정: 검증된 구·신 wrapper 해시 쌍에 대해서만 호환을 허용하세요.
- **MAJOR** `utils_local/physbench/vrepa_gen.py:159` — 구 wrapper 해시만 확인해 이후 생성 코드가 바뀌어도 구 영상을 새 코드의 결과로 건너뛸 수 있습니다. 수정: 검증된 구·신 wrapper 해시 쌍에 대해서만 `gen_conf.json`을 갱신하세요.
- **MAJOR** `utils_local/physbench/vrepa_gen.py:276` — 이전 `gen_conf.json`의 호환 처리 전에 공유 영상의 다른 기록을 엄격 비교하므로, 겹치는 구 기록이 있으면 이동 후 재개가 거부됩니다. 수정: 공유 기록 비교에도 같은 검증된 해시 호환 규칙을 적용하세요.
- **MAJOR** `utils_local/physbench/phygenbench_eval.py:583` — 구 지문을 허용해도 작업공간 키에는 새 wrapper 해시가 들어가 중단된 batch의 완료 단계를 다시 실행합니다. 수정: 검증된 호환 버전의 작업공간 키를 동일하게 정규화하세요.
- **MAJOR** `utils_local/physbench/vrepa_gen.py:267` — `--out_videos`와 `--record_dir`를 제한 없이 생성하고, `captions`의 `--out`도 임의 위치에 쓸 수 있어 결과가 `workdir/` 밖에 저장될 수 있습니다. 수정: 실제 출력 경로가 `ROOT/workdir/` 안인지 쓰기 전에 검증하세요.
- **MAJOR** `utils_local/physbench/vrepa_gen.py:217` — `--upsampled 0`에서 원문 대신 첫 마침표 앞의 평가용 caption을 생성에 사용해 여러 문장이나 문장 중간 마침표가 있는 prompt가 잘립니다. 수정: 원문 caption을 별도로 보존해 생성 입력과 영상 ID에 사용하세요.
- **MINOR** `shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces_videophy2.sh:49` — `B15V_N=0`은 0으로 나누고, CSV 행 수보다 크면 실제 선택 수와 결과 경로의 N이 달라집니다. 수정: `B15V_N`을 1부터 CSV 행 수까지 검증하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 1 MINOR)