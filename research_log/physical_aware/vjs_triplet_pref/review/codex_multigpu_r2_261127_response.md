# Codex multigpu r2 (2026-11-27) 대응
- MAJOR GPU=0,0: 진입 shell 에서 중복 GPU 번호 → exit 2. 고침.
- MAJOR base_row 가 GPU 마다 lock 없이: gstage (gate + GPU 마다 lock). 고침.
- MAJOR online GRPO rollout 을 남은 것끼리 batch: rollout 하나씩 (batch 1 고정; N·이어 하기와 무관). 고침.
- MAJOR NCCL timeout (rank 0 VJS 동안): init_process_group timeout = TP_DDP_TIMEOUT_H (기본 6 h). 고침.
- MINOR NUM_GPUS=abc 의 exit 1: 공용 multi_gpu.py (다른 thread 소유) — 그쪽에 알림. 그대로.
- MINOR --num_gpus= 빈 값: exit 2. 고침.
- MINOR 평가 단계 rc 전파: die "…" $?. 고침.
- MINOR 시험 MG_SKIP_CUDA_CHECK: 넣음. 고침.
- MINOR gpu_hours_stage 가 GPU 수 미반영: 공유 _stage.sh 계산 — 그대로 (보고에 적음).
