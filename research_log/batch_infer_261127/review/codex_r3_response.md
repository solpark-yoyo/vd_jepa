# Codex r3 대응 (batch_infer, 2026-11-27)
고침: multi_gpu.py (--num_gpus ≥ 1 검사 exit 2, CUDA_VISIBLE_DEVICES 빈 값·중복 거부 + 실제 CUDA 장치 수로 자름, worker PDEATHSIG 등록 뒤 부모 확인, 띄우는 중 신호 → 방금 띄운 것도 끔, worker env NUM_GPUS=1),
shard.merge_jsonl (목록 id 의 무효 줄은 버림), gen (N=1 끝에도 남은 shard log 합침, id 마다 하나·tmp→rename·끊긴 줄 버림), measure (scores.jsonl 없을 때 CRITICAL 고침, N=1 시작 때 남은 shard 합침,
sv/emb 없는 id 는 shard 의 다시 잰 줄을 받음, timing 은 timing.csv 에 없는 id 기준 (재진입), --device cuda:K≠0·--yield_gpu 1 과 --num_gpus>1 거부, source 비교는 ROOT 기준만),
b5 (N=1 로 끝낼 때 남은 조각 합침, device 검사), videophy_eval (기존 shard 기록의 code 지문이 다르면 멈춤, 읽기 전 trim, worker 는 부모 record 에 있는 점수 건너뜀, 다 들여온 shard 폴더만 지움),
run_sharded worker NUM_GPUS=1, 확인 shell (GPUS 중복·prompt 수 검사), batch_equiv (video 이름도 비교, 중복 id 거부).
안 고침: VideoPhy csv 줄 순서·pandas index 가 N=1 과 다를 수 있음 (점수·집계·per_video.csv 는 같음; 집계는 caption 순서), run_sharded 의 pid 등록 handshake (감시 process 를 먼저 띄워 창을 줄임),
measure 의 '점수 있고 배열만 쓴 채 끊김' (옛 점수 + 빠진 배열 + 그 사이 끊김일 때만).
