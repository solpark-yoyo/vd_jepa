# Codex 261127 r1 대응 (batch·tqdm·resume)
- MAJOR vjs_grpo 기본 T=17 과 VJS 16×6: (T−1) ≥ (vjs_T−1)·stride 검사 추가 (기본값은 그대로; shell 은 480×832×97 을 넘김). 고침.
- MAJOR vjs_grpo --stop_after `>=`: `==` 로. 고침.
- MAJOR vjs_grpo log 잘린 줄: trim_log (resume.pt iteration 까지, 마지막 행 복구). 고침.
- MAJOR encode --batch_size 음수: ≥ 1 검사. 고침.
- MAJOR LoRA ckpt/·SSv2 datasets/ 자리: 프로젝트 규칙 (CLAUDE.md). 그대로.
- MINOR trim_log 개행 없는 마지막 줄·checkpoint 행 우선: 고침.
- MINOR b12_train 섞어 이어 하기: 공유 파일이라 고치지 않고 비지원으로 문서에 적음.
- MINOR 표 단계 DB 요약 없을 때: 있는지 먼저 검사. 고침.
