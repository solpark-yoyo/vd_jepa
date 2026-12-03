- **MAJOR** `utils_local/physbench/videophy_eval.py:34` — `pending`이 미적용되어 VideoREPA를 옮긴 뒤 남은 VideoPhy·VideoPhy-2 평가가 옛 경로를 찾습니다. 수정: 해당 `pending`을 적용하고 이동 후 평가를 검증하세요.
- **MAJOR** `utils_local/physical_aware/wmreward_bon.py:49` — 기본 `wm_root`가 옛 위치에 고정되어 WMReward를 옮긴 뒤 기본 설정의 scorer 실행이 실패합니다. 수정: 해당 `pending`을 적용하세요.
- **MAJOR** `shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh:38` — 미적용 `pending` 때문에 B24가 이동한 VideoREPA의 prompt를 찾지 못합니다. 수정: 해당 `pending`을 적용하세요.
- **MAJOR** `shells/others/physical_aware/vjs_bon_body.sh:28` — 미적용 `pending` 때문에 B24가 이동한 WMReward를 찾지 못합니다. 수정: 해당 `pending`을 적용하세요.
- **MAJOR** `shells/online/exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh:135` — 지문 대상인 `phygenbench_eval.py`의 내용이 resolver 도입으로 바뀌어 기존 `run_id.txt`와 불일치하므로 B19 재개가 중단됩니다. 수정: 동등성을 검증하는 기존 지문 호환 또는 migration을 구현하세요.
- **MAJOR** `utils_local/physbench/phygenbench_eval.py:307` — 변경된 wrapper 자신의 해시가 기존 `phygenbench_fingerprint.json`과 달라 PhyGenBench 평가 재개가 거부됩니다. 수정: 기존 wrapper 지문에 대한 검증된 호환 또는 migration을 구현하세요.
- **MAJOR** `utils_local/physbench/vrepa_gen.py:126` — resolver 변경으로 `wrapper_sha`가 바뀌어 기존 `gen_conf.json`과 불일치하고 B15 생성 재개가 거부됩니다. 수정: 기존 생성 지문에 대한 검증된 호환 또는 migration을 구현하세요.
- **MAJOR** `shells/others/_paths.sh:174` — 경로를 `sed` 정규식으로 그대로 사용하므로 `BASELINES_ROOT=/tmp/baselines[1]` 같은 경로가 정규화되지 않아 지문과 재개 조건이 달라집니다. 수정: 경로를 리터럴 문자열로 치환하세요.
- **MAJOR** `shells/others/_paths.sh:166` — 상대 `BASELINES_ROOT`는 현재 작업 디렉터리를 기준으로 해석되지만 preflight와 실험 스크립트의 작업 디렉터리가 달라 서로 다른 repo를 검사하거나 사용합니다. 수정: ROOT 기준으로 통일하거나 절대 경로만 허용하세요.
- **MINOR** `shells/others/_paths.sh:166` — `BASELINES_ROOT=/`가 빈 문자열로 잘려 Python resolver와 달리 현재 디렉터리 아래를 가리킵니다. 수정: `/`를 보존해 정규화하세요.
- **MINOR** `shells/online/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces_videophy2.sh:49` — `B15V_N=0`이면 0으로 나누고, 전체 행 수보다 크면 실제 선택 수와 결과 폴더의 수가 달라집니다. 수정: `B15V_N`을 1부터 실제 행 수까지 검증하세요.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 2 MINOR)