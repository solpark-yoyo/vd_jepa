# Codex r1 대응 (batch_infer, 2026-11-27)
| # | 지적 | 대응 |
|---|---|---|
| b5 merge 조건 | merge 가 condition 검사 전 | 조건 비교 뒤에 merge (shard 조각 줄도 보고), condition.json 없으면 멈춤 |
| b5 끊긴 줄 | done 판정이 개행 없는 줄도 인정 | read_done = 개행 끝난 줄만 (shard.read_jsonl) |
| b5 rc | 지표 빠져도 shard 0 | shard 는 맡은 영상 지표가 모두 유한해야 0, 아니면 3 (num_shards 1 은 예전대로) |
| b5 condition race | 첫 실행 동시 생성 | os.link 독점 생성 후 비교 |
| gen videos_dir | mp4 만 있으면 완료 | 기존 설계 (다른 실행이 만든 공용 영상) — 안 고침 |
| gen .tmp.mp4 | 같은 영상 동시 생성 | shard 안에서는 한 영상 = 한 shard; 별 실행 동시는 기존 동작, wan.py (공용) 안 고침 |
| launcher set -e | wait 실패로 종료 | `wait … || rc=$?`, if 문으로 |
| launcher KILL | 손자 process 남음 | 감시 process (_ms_watch) 가 부모 사라지면 process group 째 TERM + pdeathsig. 시험: 손자 sleep 까지 사라짐 |
| launcher 기동 중 신호 | 나머지가 뜸 | 신호 받으면 더 띄우지 않음 |
| launcher log 기본 | ./record/log | SHARD_LOG_DIR 또는 RECORD_DIR 필수 (없으면 rc 2) |
| videophy shard rc | 빠져도 0 | shard 끝에 맡은 video 의 유효 SA·PC 확인, 없으면 SystemExit |
| videophy 끊긴 줄 | import 전 dst 미정리 | 양쪽 trim_partial 뒤 덧붙임 |
| videophy2 header | 빈 main 에 header 없음 | 새 dst 면 src 의 공식 header 먼저 |
| shard read_list | 빈 목록 성공 | header·열·빈 목록·빈 값 오류 |
추가 (leading-sgv thread): measure 완료 = 유한 점수 + sv/emb 파일, --limit 음수 거부, source.json 상대 경로 ROOT 기준 (예전 값과는 실제 경로로 비교), tqdm; _todo.sh TODO_RUN_LOCK (log 전 lock). GPU_LOCK·cache 는 이미 env 로 덮을 수 있음 (online 기본 그대로). proxy_pc_spearman 의 공유 lock 은 같은 lock 을 잡는 code 가 없어 보류.
