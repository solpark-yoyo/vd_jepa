# Codex r4 대응
고침: batch_equiv (id 마다 마지막 유효 점수, 없으면 오류), 확인 shell many() 에 SHARD_ID=0 NUM_SHARDS=1, shard.merge_jsonl (목록 id 는 마지막 완료 줄 하나, 조각에만 있는 목록 밖 id 도 보존, all_finite 재귀),
videophy 공식 script subprocess 에 PDEATHSIG (worker 가 죽으면 같이), gen log 끊긴 마지막 줄 버림, b5 merge 재귀에 --num_gpus 1, --num_gpus>1 의 --device 는 cuda/cuda:0 (cpu 는 시험 모드만),
measure 합침: 같은 id 를 여러 shard 가 쟀으면 mtime 이 가장 나중인 것 하나.
안 고침: run_sharded pid 등록 handshake (감시 process 를 먼저 띄움), N=1 의 GPU 수 검사 (계약: N=1 경로는 그대로).
