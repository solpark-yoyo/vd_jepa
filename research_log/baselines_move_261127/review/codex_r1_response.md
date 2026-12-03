# Codex r1 대응 (2026-11-27)
| # | 지적 | 대응 |
|---|---|---|
| 1-4 | pending 4 개 (videophy_eval.py, wmreward_bon.py, vjs_bon_body.sh, 100prompt shell) 미적용 | 의도: videophy_eval 은 GPU2 leading sgv n100 이 videophy 단계에서 뒤에 import, 나머지 3 개는 main-table thread 가 지금 고치는 파일. **옮기기(mv) 전에 pending/*.diff 를 적용해야 함** (보고에 순서 명시). 지금 자리(utils_local/third_party)에서는 옛 상수로도 맞게 돔 |
| 5 | B19 EVAL_ID 가 phygenbench_eval·videophy_eval 내용 변경으로 바뀜 | `FP_COMPAT` (새 판 sha=바로 전 판 sha) + `FP_SUB=1 eval_code` 로 전 판 지문 `EVAL_ID_OLD` 계산 → run_id.txt·완료 표시가 전 판이면 새 지문으로 갈아씀. 검증: 전 판 파일로 옛 식 code_fp = 116d8c7dd5ac8e24 = 새 식 FP_SUB=1 값 |
| 6 | phygenbench_eval wrapper 지문 | `WRAPPER_COMPAT={0e6ae59b0377c22f}` + `same_eval`: wrapper 만 전 판이고 나머지가 같으면 인정 (작업공간 이름은 새 key hash 라 끊긴 batch 는 새 작업공간에서 다시; 끝난 prompt 는 jsonl 로 건너뜀) |
| 7 | vrepa_gen wrapper_sha | `WRAPPER_SHA_COMPAT={864321d858132270}`: 차이가 wrapper_sha 뿐이고 전 판이면 gen_conf 갈아씀 (workdir 의 11 개 gen_conf 는 a1afab…·dd4f9e… 라 원래도 안 맞음 — 그대로 멈춤) |
| 8 | baseline_canon 의 sed 정규식 | awk 글자 그대로 치환 + 뒤 글자 경계 (VideoREPA_x 는 그대로). 시험 `test_canon_literal_and_neighbour` |
| 9 | 상대 BASELINES_ROOT 가 PWD 기준 | python·shell 모두 ROOT 기준 + normpath (`realpath -m -s`). 시험 `test_relative_env_is_root_based` |
| m1 | BASELINES_ROOT=/ | realpath 정규화로 `/VideoREPA` (python 과 같음) |
| m2 | B15V_N=0 | 이번 변경과 무관한 기존 동작 → 안 고침 |
