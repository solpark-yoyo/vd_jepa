# Codex 261127 r2 대응
- MAJOR vjs_grpo 기본 T=17 이 VJS 창보다 짧음: 기본을 shell 과 같은 480×832×97 로 (shell 은 원래 값을 넘김 → 실행 결과 그대로). 고침.
- MAJOR micro_batch 가 conf 밖: 1 (기본) 이 아니면 conf 에 넣음 (기본값의 conf·resume 은 예전 그대로). 고침.
- MINOR log·곡선이 ckpt/ 에: b12_train 과 같은 자리 (프로젝트 규칙), workdir record/train 에 복사됨. 그대로.
- MINOR resize_meta 저장 순서: 메타 먼저, 완료 지문 나중. 고침.
- MINOR 마지막 checkpoint 뒤 곡선: LoRA 저장 전에 다시 그림. 고침.
