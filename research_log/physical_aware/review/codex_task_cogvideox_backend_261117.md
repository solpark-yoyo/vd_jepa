# Codex 작업: CogVideoX-5B 바탕 모델로 LoRA 학습·생성이 되게 code 추가

ROOT = 이 저장소 (`utils_local/`, `shells/` 가 있는 곳). 대화·주석·문서는 한국어, 식별자는 원문.

## 목적
지금 LoRA 학습 (`utils_local/lora_train/train.py`, losses `utils_local/lora_train/losses/*.py`) 과 생성 (`utils_local/jepa_reward/gen.py`) 은
Wan2.2-TI2V-5B 전용 (`utils_local/jepa_reward/wan.py`) 이다. 같은 학습·생성을 CogVideoX-5B 로도 돌릴 수 있게 바탕 모델 backend 를 더한다.
- CogVideoX-5B 가중치: `ckpt/original_ckpt/ours/CogVideoX-5b/` (diffusers 형식)
- VideoREPA 공식 CogVideoX 학습 code (참고 기준, 고치지 말 것): `utils_local/third_party/VideoREPA/finetune/` (trainer.py, models/, configs/, scripts/), 공식 inference: `utils_local/third_party/VideoREPA/inference/`
- 공개 VideoREPA-5B LoRA: `ckpt/original_ckpt/baselines/videorepa/released/VideoREPA_5B/`

## 요구
1. backend 선택 인자 (`--backbone wan|cogvideox`, 기본 wan) 를 train.py·gen.py 에 더하고, Wan 경로의 동작·출력·condition (resume 지문) 은 기본값에서 바이트 단위로 그대로 둔다.
2. CogVideoX backend: transformer 불러오기, LoRA 주입·저장 (diffusers 의 CogVideoX LoRA 형식과 호환되게 — 공개 VideoREPA_5B LoRA 를 같은 loader 로 읽을 수 있어야 함),
   학습 목표 (CogVideoX 의 v-prediction / DDPM scheduler 와 timestep 처리 — VideoREPA finetune 의 방식 그대로), latent 준비 (VAE encode, 공식 해상도·frame 규칙),
   생성 (공식 inference 의 해상도·frame·step·guidance, seed 고정).
3. loss: base (FM 대응 = 공식 diffusion loss), repa (VideoREPA TRD loss — 공식 finetune 의 구현을 기준으로, 기존 `losses/repa.py` 와 같은 인터페이스),
   aprx_vjs, vjs_rw 가 backend 에 상관없이 돌게 한다. backend 별로 다른 부분 (decode, x0 추정, timestep) 은 backend 모듈 안에 둔다.
4. 실험 code 규칙: batch 인자, 중단 후 같은 명령으로 이어 하기 (resume.pt: 가중치·optimizer·step, 설정 다르면 멈춤), 출력은 tmp → rename,
   kill/Ctrl-C 는 "중단" 으로 기록. 4090 (24 GB) 에 맞게 CPU offload·VAE tiling·gradient checkpointing 옵션.
5. CPU 로 도는 pytest 를 `utils_local/check/tests/lora_train/` 에 더한다 (작은 가짜 모델로 backend 인터페이스·resume·Wan 기본값 불변 확인).
   `bash shells/check/pytest.sh` 가 통과해야 한다.
6. 하지 말 것: GPU 실행, 패키지 설치·버전 변경, 다운로드, 파일 삭제, `shells/` 의 실행 중일 수 있는 run_*.sh·몸통 shell 수정 (새 shell 이 필요하면 새 파일로),
   `utils_local/third_party/` 수정, `ckpt/`·`datasets/` 쓰기.

## 끝나면
바꾼·새로 만든 파일 목록, 설계 요약, 공식 code 와 다른 점, pytest 결과를 마지막 메시지로 남긴다.
