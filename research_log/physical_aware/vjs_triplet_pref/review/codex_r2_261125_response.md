# Codex r2 (2026-11-25) 대응
- MAJOR 무작위 대조군 구성: 의도적으로 같은 두 영상 (VJS 최고·최저) 의 라벨만 동전 던지기 → 학습 영상 내용·짝 난이도는 dpo_vjs 와 같고 라벨만 다름 (VJS 라벨 효과 분리). 문서에 이유 적음. 바꾸지 않음.
- MAJOR base 해상도: base subprocess 에 GEN_H/W/T 도 넘김. 고침.
- MAJOR OpenVid 지문: 파일 전체 sha256 (python prompt_ident·shell DB cond 둘 다). 고침.
- MINOR latent 누락 복구: gen.py 는 latent 를 mp4 보다 먼저 같은 out 에 저장 (DB 폴더는 이 실행 전용) → mp4 만 있는 경우는 생기지 않음; db 단계 검사로 멈춤은 남김. 그대로.
- MINOR 학습 기록이 ckpt/ 에: b12_train (B12 와 같은 재사용 code) 의 출력 꼴 그대로, workdir record/train 에 복사. 그대로.
- MINOR TP_VP2=0 이면 VP2 경로를 비움. 고침.
- MINOR GRPO log 행 복구: GRPO 는 실행하지 않음 (준비만) → 실행 결정 때 고침 (TODO).
