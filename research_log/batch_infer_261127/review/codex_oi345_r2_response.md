# open_issues 3–5 Codex r2 대응 (pending diff)
고침: measure 합침은 shard lock 을 모두 잡은 뒤 점수를 읽음; video_fp = 파일 전체 sha256 (+크기); stage_times.csv 의 옛 5 열 header 에 ngpu 를 더함 (tmp → mv);
단계의 GPU 수 = STAGE_GPUS > NUM_GPUS > B24_NUM_GPUS > 1.
