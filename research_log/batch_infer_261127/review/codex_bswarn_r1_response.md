# batch_size 기록·[warn] Codex r1 대응
고침: gen 을 --num_shards 로 직접 돌려도 자기 기록 gen_runs.s<i>of<n>.json 에 적고 모든 기록과 비교; measure 는 shard 도 모든 args*.json 과 비교;
VideoPhy 는 shard 도 부모 record 의 runs 와 비교, 실행 기록을 평가 전에 남김 (끊겨도 남음); shard 기록은 합칠 때 부모로 옮김 (이미 있음).
안 고침: --videos_dir 공유 영상의 다른 실행 batch_size 확인 (공용 video_out.py — main-table thread 파일 — 의 영역); 다른 thread 분석기의 점수 고르는 규칙
(merge_scores 는 seq 규칙으로 바꿈, 다른 thread 의 분석 code 는 손대지 않음).
