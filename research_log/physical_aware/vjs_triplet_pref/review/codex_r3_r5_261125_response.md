# Codex r3 (480×832×97 판)·r4 (실영상 DB)·r5 (실영상 DPO·GRPO) 대응 (2026-11-25)
r3
- MAJOR 실행 폴더 섞임: run 폴더·cond 를 DB 이름마다 (_runs/.../<key>/<DB 이름>/). 고침.
- MAJOR offload 가 생성 조건에 없음: DB cond 에 offload, base 는 record/<setting>/tp_gen_cond.txt 로 지킴. 고침.
- MAJOR LoRA 가 ckpt/: 프로젝트 규칙 (ckpt/lora_ckpt). 그대로.
- MAJOR baseline 공유 경로 충돌: wd_guard_generation 이 다른 해상도·seed 를 섞지 않고 멈춤 (의도). 지금 baseline 폴더 없음. 그대로.
- MINOR gen latent 복구: gen.py 는 latent 를 mp4 보다 먼저 저장. 그대로.
r4
- MAJOR measure stride 6 의 6·7 섞인 간격: main table (B20·B24) 과 같은 code 를 그대로 써서 비교 가능하게 둠. 그대로 (기록).
- MAJOR 짧은 영상: min_frames 49 (DPO 49 frame·VJS T16 4 fps 46 frame 둘 다). 고침.
- MAJOR 공유 videos 폴더: index.csv (extract 가 푼 목록) 만 후보, 전체 20 조각을 푼 뒤 고름, select.json 에 index sha. 고침.
- MAJOR mp4 재사용 지문: convert.json (webm·mp4 sha) 다르면 다시 변환. 고침.
- MAJOR measure 재개 지문: measure 의 video_sha256.json (기존 code) 이 영상 내용을 봄. 그대로.
- MAJOR validation.json 필수: 고침.
- MAJOR u_mag 결측: 정책 = 기록만 (n_umag_missing), 라벨은 VJS 만. 표는 수 경고. 고침 (정책 명시).
- MAJOR 표 u_mag 표본: arm 마다 유효 수 경고, 짝 비교는 공통 영상. 고침.
- MAJOR baseline 경로·offload: 위 r3 과 같음.
r5
- MAJOR VJS 구간 ≠ DPO 구간: VJS window start (앞 46 frame ⊂ 앞 49). 고침.
- MAJOR 원본 지문: convert.json·measure video_sha256 로 지킴. 그대로.
- MAJOR encode 재사용 지문: inputs.json (영상 sha·caption sha) 다르면 다시 인코딩. 고침.
- MAJOR 추출 캐시가 datasets/: CLAUDE.md "datasets/ = 입력 data" 규칙. 그대로.
- MINOR 머리말 344→앞 100, GRPO conf 에 fps, GRPO log 행 resume 복구, OpenVid 검사는 생성 DB 일 때만: 고침. 학습 log 자리 (ckpt/) 는 b12_train 그대로.
r6 (offline 그룹 학습)
- MAJOR 재변환 뒤 옛 VJS: select 가 VJS 폴더가 있을 때 재변환이 필요하면 멈춤. 고침.
- MAJOR extract 크기만 비교: bytes 대조. 고침.
- MAJOR group cache·manifest 원자성: 그룹 파일 안에 입력 지문 (fp) 을 넣고 그걸로 판단. 고침 (encode 는 inputs.json 이 끝에만 갱신되어 중간 중단 뒤 다시 인코딩 쪽으로 안전).
- MAJOR 표 arm: 표 = 이번 TP_ARMS (base 필수). 고침.
- MAJOR 머리말 GRPO: offline 그룹 학습 arm 과 online (준비만) 을 구분해 적음. 고침.
- MAJOR ckpt/·datasets/ 자리: 프로젝트 규칙. 그대로.
- MINOR CSV 잘린 줄 정리, gradient 상한 식 고침 ((|A_i|+mean|A|)/K) + 시험, PL acc 엄격 비교. 고침.
r7
- MAJOR mp4 삭제 뒤 재생성 + 옛 VJS: VJS 폴더가 있으면 어떤 재변환도 멈춤. 고침.
- MAJOR index 합치기: index = 이번 조각에서 확인한 영상만, index_chunks.json 에 조각 이름·크기. 고침.
- MAJOR 그룹 cache 섞임: 학습기가 manifest src 와 그룹 파일 fp 를 대조. 고침.
- MAJOR vjs_sign: 실영상 DB summary 의 vjs_sign 과 TP_VJS_SIGN 이 다르면 멈춤. 고침.
- MAJOR VideoPhy caption: PC 질문은 caption 을 쓰지 않음 (SA 만 영상별 label) → 문서에 명시. 고침 (문서).
