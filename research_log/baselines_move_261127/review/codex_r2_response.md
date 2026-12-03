# Codex r2 대응 (2026-11-27)
| # | 지적 | 대응 |
|---|---|---|
| 1·2 | 옛 wrapper sha 만 보면 뒤에 code 가 또 바뀌어도 인정 | (바로 전 판, 이번 판) **짝** 으로만 인정: `utils_local/common/baselines.py` `WRAPPER_COMPAT` + `wrapper_compat()` (이번 판 sha 는 wrapper 파일 자신에 못 적어 baselines.py 에 둠). 시험이 짝의 이번 판 = 지금 파일 sha 인지 확인 → 파일을 또 고치면 시험이 실패해 짝을 다시 확인하게 됨 |
| 3 | vrepa_gen: check_shared 가 호환 전에 다른 실행 기록과 엄격 비교 | `migrate_wrapper_sha()` 를 check_shared 앞에서: 자기·같은 영상 폴더의 다른 실행 (VO.peer_records) gen_conf 가 wrapper_sha 만 다르고 검증된 짝이면 갈아씀 (공용 video_out.py 는 안 고침) |
| 4 | phygenbench 작업공간 키가 새 wrapper | 호환이면 기록된 옛 지문을 그대로 key 로 씀 (check_fingerprint 가 쓸 key 를 돌려줌) → 작업공간 이름 같음 |
| 5 | vrepa_gen 출력 경로 workdir 밖 허용 | 이번 변경과 무관한 기존 동작 (shell 이 경로를 정함) → 안 고침 |
| 6 | vrepa_gen --upsampled 0 caption 자름 | 기존 동작 (공식 VideoREPA 규칙 따름) → 안 고침 |
| m | B15V_N=0 | 기존 동작 → 안 고침 |
B19 `FP_COMPAT` 도 (이번 판 전체 sha = 바로 전 판 전체 sha) 짝 (phygenbench_eval 08416b61…, videophy_eval pending 적용 뒤 784bd5c2…).
