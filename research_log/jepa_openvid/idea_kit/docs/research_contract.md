# Research Contract: JEPA-OpenVid — V-JEPA 2 JEPA-SCORE 로 OpenVid-1M real video 의 major·minor 구분

> 실행 중에 바뀌는 것은 이 문서가 아니라 `refine-logs/EXPERIMENT_TRACKER.md` 와 `results/` 에 적는다. 기준을 바꾸면 Key Decisions 에 날짜와 이유를 남긴다.

## Selected Idea

- 출처: 2026-11-05 meeting 의 질문과 2026-11-13 의 지시 (`IDEA.md`). `/idea-discovery` 를 거치지 않았다.
- 질문: V-JEPA 의 quantity 로 physically plausible 한 quantity 를 만들 수 있는가. 그 선행 질문으로, JEPA-SCORE 가 real video 를 major / minor 로 가르는지와 그 순서가 dynamics 를 반영하는지를 본다.

## Core Claims

- **C1 (primary)**: JEPA-SCORE 는 real video 에 재현 가능한 major / minor 순서를 준다. 증거: window (center 대 start) 사이 Spearman ρ ≥ 0.8, T (8 대 16) 사이 ρ ≥ 0.7, 수치 조건 사이 차이 ≤ clip 간 SD 의 1 %, pixel 통계만의 5-fold CV R² < 0.5.
- **C2 (supporting)**: JEPA-SCORE 는 시간 구조에 민감하다. 증거: 같은 clip 의 paired 비교에서 reverse 의 Δ < 0 비율 ≥ 0.65 (95 % CI 하한 > 0.5), shuffle ≥ 0.8, 두 변형의 |Δ| 중앙값 > hflip 대조의 것.
- **Anti-claim**: score 는 입력 복잡도, 움직임 양, frame 겉모습만 따른다. B3 의 R² ≥ 0.5 이거나 reverse ≈ orig 이면서 freeze ≥ orig 이면 이쪽을 받아들인다.

## Method Summary

- Model: V-JEPA 2 ViT-L (vjepa2-vitl-fpc64-256), frozen, eval, fp32. 학습 없음.
- Frame: 공식 loader 규칙 (frame 간격 = ceil(native fps) // 4, T = 16, center window). stream 의 색 tag 대로 RGB 로 바꾸고, 짧은 변 292 로 uint8 resize 한 뒤 256² center crop.
- Score: f = 마지막 LayerNorm 뒤 patch token 평균 (K = 1,024), J = ∂f/∂x, score = Σ_k log max(σ_k(J), 1e-6). σ 는 float64 J Jᵀ 의 고유값에서 구한다.
- 기록: clip 마다 score, singular value, embedding, pixel 통계 (png_bpp, frame_diff, grad_mag, luma), 걸린 시간과 peak VRAM.

## Experiment Design

- Data: OpenVid-1M.csv 의 seed 0 무작위 표본 (순서 고정, 앞 N 개 = 크기 N 의 무작위 표본).
- M0 (sanity) → M1 (표본 전체, T = 16: B1, B3) → M2 (앞 N_SUB clip × 변형 4 개: B4) → M3 (앞 N_SUB clip × {window = start, T = 8}: B2).
- 계획한 수는 N_MAIN = 1,000, N_SUB = 200 이다. GPU 시간 상한 (48 GPU-h) 에 맞지 않으면 M0 의 측정으로 둘을 같은 비율로 줄인다.
- 분석: 순위 상관 (Spearman, Kendall, 상·하위 10 % 겹침), paired Δ 의 부호 비율과 bootstrap CI, Wilcoxon + Holm, rank 회귀의 5-fold CV R².

## Baselines

- 비교 method 는 없다 (측정 실험). 대조는 hflip (시간 구조를 깨지 않는 변형) 과 pixel 통계이다.
- 선택 (B5): V-JEPA 2 predictor surprise, Jacobian 없는 대체량.

## Current Results

- score 측정값은 아직 없다.
- 2026-11-14 온라인 서버 CPU 확인: 진짜 ViT-L 가중치로 env vd 와 image t35-v41 의 model 입력과 embedding 이 같고 (차이 0), 공식 transformers class 와도 같다. 단위 시험 env vd 28 passed, image 26 passed + 2 skipped.
- 온라인 GPU 확인 (T 별 clip 당 시간, peak VRAM) 은 GPU 대기 중이다. 결과가 오면 여기에 적는다.

## Key Decisions

- 2026-11-13: 온라인 서버는 기능 확인만, 측정은 오프라인 (연구자 결정).
- 2026-11-13: transformers 없이 순수 torch 로 V-JEPA 2 를 연다 (RUN_IMAGE 의 transformers 4.49 에 class 가 없다).
- 2026-11-13: frame 색 변환은 stream tag 를 따르고 resize 는 uint8 로 한다 (온라인과 오프라인 환경이 같은 model 입력을 내게 하려고).
- 2026-11-13: GPU 시간 상한에 맞춰 clip 수를 같은 비율로 줄이는 규칙 (코드 작성 쪽이 정함, 연구자 확인 전).
- 2026-11-14: 오프라인 본 측정은 aris_ps_v0 idea 폴더로 넘긴다 (연구자 결정).
- 2026-11-14: 자리는 새 run `run_20261114_jepa` 의 idea_01 이다. run_20261113 과 따로 묶고 돌린다 (연구자 결정).
- 2026-11-14: target 서버는 하네스 기본 H100 (python 3.10, torch 2.9.0) 이다. 완성 image 가 없어서 run image 를 base 위에 만든다 (하네스 규칙). requirements.txt 에서 torch 를 뺐다 (base 가 준다).

## Status

- 코드와 계획: 준비됨. idea 폴더: 만듦 (2026-11-14, `runs/run_20261114_jepa/ideas/idea_01`). smoke: run image `aris-ps-run_20261114_jepa:h100` 안에서 pass (2026-11-14). 환경: BUILD, run image 와 ddiff tar 만듦 (올리지 않음), ENV_CHECK MISSING_ONLY (av·pytest 는 run image 에 있음). 기준값: `configs/ref_made.npz`, `configs/ref_clip0.npz` 있음. 온라인 GPU 확인: GPU 대기. 표본 clip: 온라인 서버에 1,000 개 (실패 0, 모두 읽힘), 오프라인 서버로는 아직. Codex 코드 리뷰: 하지 않음.
