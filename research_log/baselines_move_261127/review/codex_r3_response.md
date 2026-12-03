# Codex r3 (확인 round) 대응 (2026-11-27)
| # | 지적 | 대응 |
|---|---|---|
| 1 | B19 지문은 resolver 가 고른 VideoREPA 를 hash 하는데 videophy_eval.py (pending) 는 옛 경로를 씀 | 지금 자리에서는 둘이 같은 폴더. **mv 전에 pending 적용** 이 필수 순서 (보고·README 의 mv 순서 0 단계). code 변경 없음 |
| 2 | eval_code 에 common/baselines.py 가 없음 | 안 넣음: 평가에 쓰이는 공식 repo 내용은 resolver 가 고른 폴더 그대로 code_fp 에 들어감 (자리 규칙이 바뀌어 다른 폴더를 고르면 그 내용 hash 가 바뀜). baselines.py 를 넣으면 바로 전 판 run_id 와의 호환이 깨짐 |
| 3 | phygenbench single 단계 NaN 검사 | 기존 동작, 이번 변경과 무관 → 안 고침 |
| 4 | vrepa_gen 출력 경로 workdir 경계 | 기존 동작 (r2 #5 와 같음). migrate 는 같은 record/<prompt_name>/ 아래 형제 기록만, wrapper_sha 한 값만 바꿈 |
| 5 | B19 GPU lock·gpu_yield 가 ~/tmp | 기존 동작 → 안 고침 |
