# open_issues 3–5 Codex r1 대응 (pending diff)
고침: shard 합침은 id 마다 seq 최대 줄 (실패 줄 포함) 하나 (merge_shard_files·merge_scores 같은 규칙), video_fp 는 decode 전에 구해 그 줄에 적음,
videophy 실행 기록은 평가가 끝난 뒤 (실제로 평가한 SA·PC 수와 함께) 덧붙이고 shard 의 기록은 부모로 옮긴 뒤 shard 를 지움,
GPU-h 는 stage_times.csv 의 줄마다 gpu_sec × ngpu (GPU 단계에서 env NUM_GPUS, 없으면 1; ngpu 없는 옛 줄은 지금 gpu_count).
안 고침: video_fp 가 없는 옛 줄을 다시 재게 하는 것 (지금 있는 모든 측정을 다시 하게 됨 → 옛 줄은 그대로 인정), shard 가 부모 csv 점수를 쓸 때의
지문 검사 (부모 실행이 worker 를 띄우기 전에 부모 record 의 지문 (ckpt·code·video) 을 확인함), multi-GPU shard 단계를 stage gpu=0 으로 부르는 호출 (호출하는 쪽이 gpu=1 로).
