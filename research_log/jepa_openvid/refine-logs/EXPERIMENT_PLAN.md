# Experiment Plan

**Problem**: V-JEPA 의 quantity 로 physically plausible 한 quantity (video reward 의 재료) 를 만들 수 있는가. 그 선행 질문으로, V-JEPA 2 의 JEPA-SCORE 가 real video 를 major / minor 로 가르는지, 그리고 그 순서가 dynamics 를 반영하는지 확인한다.
**Method Thesis**: Frozen V-JEPA 2 ViT-L encoder 의 JEPA-SCORE (mean-token embedding 의 input Jacobian 에 대한 Σ log σ_k, 값만 측정) 는 OpenVid-1M clip 에 재현 가능한 major / minor 순서를 주며, 이 값이 dynamics 를 담는다면 같은 clip 의 시간 구조만 깨뜨렸을 때 nuisance 로 설명되는 폭보다 크게 낮아진다.
**Date**: 2026-11-13

> 고정 조건: 학습 없음 (parameter frozen, backprop 으로 무엇도 갱신하지 않음), score 의 gradient 를 쓰지 않고 값만 잰다. 온라인 4090 서버는 기능 확인 (M0) 만, 측정 (M1 이후) 은 오프라인 서버에서 한다. 아래 수치 기준은 제안값이며 M1 시작 전에 고정한다.

## Claim Map
| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|-----------------|-----------------------------|---------------|
| C1 (primary): JEPA-SCORE 는 real video 에 재현 가능한 major / minor 순서를 준다 | 순서가 측정 조건이나 pixel 통계에 좌우되면 quantity 로 쓸 수 없다 | window (center vs start) 사이 Spearman ρ ≥ 0.8, T (8 vs 16) 사이 ρ ≥ 0.7; 수치 조건 (chunk, batch) 사이 차이가 clip 간 SD 의 1 % 이하; pixel 통계만으로 예측한 5-fold CV R² < 0.5 | B1, B2, B3 |
| C2 (supporting): JEPA-SCORE 는 시간 구조 (dynamics) 에 민감하다 | physical plausibility 의 필요 조건이다. frame 이 같아도 시간 순서가 깨지면 값이 달라져야 한다 | 같은 clip 의 paired 비교에서 reverse 의 Δ < 0 비율 ≥ 0.65 (95 % CI 하한 > 0.5), shuffle 의 비율 ≥ 0.8, 두 변형의 \|Δ\| 중앙값이 hflip 대조의 \|Δ\| 중앙값보다 큼 | B4, B5 |
| Anti-claim: score 는 input complexity, motion 의 양, frame 의 겉모습만 따른다 | 참이면 plausibility quantity 가 아니라 complexity proxy 이다 | B3 의 R² ≥ 0.5 이거나, B4 에서 reverse ≈ orig 이면서 freeze ≥ orig | B3, B4 |

## Paper Storyline
- Main paper must prove: (1) JEPA-SCORE 가 real video 에 major / minor 순서를 주고 그 순서가 재현된다 (B1, B2). (2) 그 순서가 low-level nuisance 로 환원되지 않는다 (B3). (3) 같은 clip 의 시간 구조를 깨면 score 가 낮아진다 (B4).
- Appendix can support: predictor surprise 와의 비교, Jacobian 없는 싼 대체량, embedding 의 Gaussian 가정 점검, label 이 있는 physics benchmark, real vs generated (B5).
- Experiments intentionally cut: LoRA 나 reward fine-tuning 같은 학습, score gradient 를 쓰는 guidance, ViT-g 와 384 px, 대규모 generated video benchmark, human rating.

## Experiment Blocks

### Block 1: OpenVid-1M 무작위 표본의 major / minor
- Claim tested: C1
- Why this block exists: JEPA-SCORE 는 image 에서만 보고되었다 (arXiv 2510.05949). video 에서 값의 분포와 major / minor 의 실제 모습을 먼저 확인한다.
- Dataset / split / task: OpenVid-1M.csv (1,019,957 clip) 에서 seed 0 무작위 표본 n = 1,000. 순서는 sha256("seed:파일 이름") 로 정하므로 앞 N 개가 곧 크기 N 의 무작위 표본이다. 한 window (T × frame 간격) 가 들어가는 clip 만 대상으로 한다.
- Compared systems: 비교 대상 없음 (기술 통계). major = score 상위, minor = score 하위.
- Metrics: score 분포 (min, median, max, IQR), 측정 성공률, eps 아래 singular value 개수, major / minor Top 9 · 25 sheet (model 이 본 frame).
- Setup details: V-JEPA 2 ViT-L (vjepa2-vitl-fpc64-256), frozen, eval, fp32. Frame 은 공식 loader 규칙 (frame 간격 = ceil(native fps) // 4, T = 16, center window), 전처리는 공식 processor 와 같은 연산이다 (짧은 변 292 로 resize 뒤 256² center crop). 다만 온라인 env 와 오프라인 실행 image 가 같은 model 입력을 내도록 frame 은 stream 의 색 tag (matrix, range) 대로 RGB 로 바꾸고 resize 는 uint8 로 하며, encoder 와 전처리는 transformers 없이 순수 torch 로 실행한다 (공식 class 와 token 이 같은 것을 시험으로 확인). f = 마지막 LayerNorm 뒤 patch token 평균 (K = 1,024), J = ∂f/∂x (16 × 3 × 256² 차원), score = Σ_k log max(σ_k, 1e-6), singular value 는 float64 eigvalsh(J Jᵀ) 로 구한다. 무작위성이 없으므로 seed 반복은 두지 않는다.
- Success criterion: 측정 성공률 ≥ 99 %, non-finite 0 개, eps 아래 singular value 가 clip 당 1 개 이하 (마지막 LayerNorm 이 만드는 구조적 0 하나), clip 간 score SD 가 B2 의 수치 반복 오차의 100 배 이상.
- Failure interpretation: 분포 폭이 수치 오차 수준이거나 eps 아래 값이 여럿이면 exact Jacobian JEPA-SCORE 는 이 T 에서 쓸 수 없다고 판단하고, T 를 줄이거나 top-k singular value 로 바꾼다.
- Table / figure target: Table 1 (분포 요약), Fig. 1 (histogram 과 major / minor sheet)
- Priority: MUST-RUN

### Block 2: 순서의 재현성
- Claim tested: C1
- Why this block exists: clip 의 score 가 뽑은 frame 이나 T, 수치 경로에 따라 바뀌면 clip 단위의 major / minor 가 성립하지 않는다.
- Dataset / split / task: 표본의 앞 200 clip.
- Compared systems: window center vs start (T = 16), T = 16 vs T = 8 (center), 수치 조건 JAC_CHUNK 8 vs 16 과 BATCH 1 vs 2 (M0 에서 pilot clip 으로 확인).
- Metrics: Spearman ρ, Kendall τ, 상위 / 하위 10 % 의 겹침 (Jaccard), 수치 조건은 max \|Δscore\| 와 clip 간 SD 에 대한 비.
- Setup details: Block 1 과 같다. 바꾸는 것은 WINDOW, T, JAC_CHUNK, BATCH 하나씩이다.
- Success criterion: window 사이 ρ ≥ 0.8, T 사이 ρ ≥ 0.7, 수치 조건 사이 max \|Δ\| ≤ clip 간 SD 의 1 %.
- Failure interpretation: window 사이 ρ 가 낮으면 score 는 clip 이 아니라 뽑힌 frame 의 성질이다. 여러 window 평균으로 바꾸고 비용을 다시 잡는다. T 사이 ρ 가 낮으면 T 를 16 (학습 조건) 으로 고정하고 그 사실을 보고한다.
- Table / figure target: Table 2
- Priority: MUST-RUN

### Block 3: Nuisance 통제
- Claim tested: C1 대 Anti-claim
- Why this block exists: likelihood 계열 score 는 input complexity 를 따라가는 것으로 알려져 있다 (Serra et al. 2020, Nalisnick et al. 2019). JEPA-SCORE 원 논문에는 이 분석이 없다.
- Dataset / split / task: Block 1 의 n = 1,000.
- Compared systems: (a) clip 별 pixel 통계: png_bpp (PNG 무손실 bit/pixel), frame_diff, grad_mag, luma. (b) OpenVid CSV column: aesthetic score, motion score, temporal consistency score, camera motion, fps, seconds. (c) embedding norm.
- Metrics: 각 변수와 score 의 Spearman ρ, rank 변환 선형 회귀의 5-fold CV R² ((a) 만, (a) + (b) + (c)), residual score 의 major / minor sheet.
- Setup details: pixel 통계는 model 이 본 uint8 clip 에서 계산해 scores.jsonl 에 함께 적는다. 추가 GPU 비용은 없다.
- Success criterion: (a) 만의 CV R² < 0.5 이고 \|ρ(score, png_bpp)\| < 0.7.
- Failure interpretation: 기준을 넘으면 Anti-claim 을 받아들이고 "JEPA-SCORE 는 video 에서 주로 complexity 를 따른다" 로 보고한다. B4 는 residual score 로도 다시 본다 (reverse 는 pixel 통계가 원본과 같으므로 그대로 유효하다).
- Table / figure target: Table 3, Fig. 2 (score 대 png_bpp · motion score 산점도)
- Priority: MUST-RUN

### Block 4: 시간 변형 paired 비교
- Claim tested: C2
- Why this block exists: 질문의 핵심이다. 내용이 같은 clip 에서 시간 구조만 바꾸어 score 가 dynamics 를 보는지 직접 확인한다.
- Dataset / split / task: 표본의 앞 200 clip (Block 2 와 같은 clip).
- Compared systems: orig 대 reverse (역재생), shuffle (clip 마다 고정된 무작위 순서), freeze (가운데 frame 을 T 번 반복), 대조 hflip (좌우 반전, dynamics 유지).
- Metrics: Δ = score(변형) − score(orig). Δ < 0 인 clip 비율과 Δ 중앙값의 paired bootstrap 95 % CI, Wilcoxon signed-rank (변형 3 개에 Holm), hflip 의 \|Δ\| 중앙값을 noise floor 로 둔다.
- Setup details: T = 16, 원본과 같은 frame 을 쓰고 순서 (또는 좌우) 만 바꾼다. pixel 값은 바뀌지 않으므로 reverse 는 png_bpp, grad_mag, luma, frame_diff 가 원본과 같다.
- Success criterion: reverse 의 Δ < 0 비율 ≥ 0.65 (CI 하한 > 0.5), shuffle 의 비율 ≥ 0.8, 두 변형의 \|Δ\| 중앙값 > hflip 의 \|Δ\| 중앙값.
- Failure interpretation: orig ≈ reverse ≈ shuffle (hflip noise 안) 이면 score 는 겉모습의 density 이며 plausibility quantity 가 아니다. shuffle ≪ orig 이고 reverse ≈ orig 이면 시간 연속성만 본다. freeze > orig 가 다수이면 정지·단순 편향이며 reward 로 쓰면 움직임을 억제한다.
- Table / figure target: Table 4, Fig. 3 (변형별 Δ 분포)
- Priority: MUST-RUN

### Block 5: 비교 quantity 와 외부 label
- Claim tested: C2 (보강), 단순성과 V-JEPA 필요성
- Why this block exists: encoder 만 쓰는 density score 와 predictor 를 쓰는 surprise 를 같은 clip 에서 비교한 결과가 문헌에 없다. Jacobian 없이 같은 순서가 나오면 exact Jacobian 은 필요 없다.
- Dataset / split / task: Block 4 의 200 clip 과 변형. label 이 있는 set 은 IntPhys 2 (possible / impossible), 기존 Wan2.2 pilot 의 real 대 generated clip.
- Compared systems: V-JEPA 2 predictor surprise (arXiv 2502.11831 방식), top-k singular value score, embedding kNN density 와 norm, embedding 의 Gaussian 점검.
- Metrics: 변형 paired accuracy (어느 quantity 가 orig 를 더 자주 맞히는가), JEPA-SCORE 와의 Spearman ρ, IntPhys 2 pair accuracy.
- Setup details: 같은 checkpoint, 같은 frame. IntPhys 2 는 다운로드와 license (CC BY-NC) 확인이 먼저 필요하다.
- Success criterion: JEPA-SCORE 의 paired accuracy 가 surprise 와 같거나 높다. 싼 대체량과 ρ ≥ 0.9 이면 대체량을 채택한다.
- Failure interpretation: surprise 가 뚜렷이 낫다면 reward 의 재료는 density 가 아니라 surprise 이다.
- Table / figure target: Appendix Table A1, A2
- Priority: NICE-TO-HAVE

## Run Order and Milestones
| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|-----------|------|------|---------------|------|------|
| M0 | Sanity: 온라인 4090 에서 기능 확인 (pilot clip 20 개). 오프라인에서는 `bash RUN.sh M0` 가 같은 확인을 표본 clip 으로 다시 하고, 온라인 기준값 대조와 표본 census 를 더한다 | R000–R005 (오프라인은 R006, R007 도) | pytest 통과, run_check.sh 모든 단계 통과, T 별 clip 당 시간과 peak VRAM 확보 (timing.csv), eps 아래 singular value ≤ 1, 수치 조건 일치. 오프라인: 기준값과 일치, 읽히는 clip ≥ 99 % | GPU 1 h 이내 | T = 16 이 24 GB 에서 안 되거나 느림. 실패한 단계는 기록하고 다음 단계로 간다 |
| M1 | Main: 오프라인에서 n = 1,000, T = 16 (B1, B3) | R104–R105 (R101–R103 은 그 전에 온라인에서 하는 준비: 표본 목록, clip 받기, 반입) | 앞 200 개가 끝난 시점에 B1 기준을 먼저 본다 | 1,000 × s16 | clip 다운로드 승인, 오프라인 반입 |
| M2 | Decision: 앞 200 × 변형 4 개 (B4) | R201–R205 | B4 의 판정 규칙 | 800 × s16 | 효과가 hflip noise 안에 묻힘 |
| M3 | Reliability: 앞 200 × {window = start, T = 8} (B2) | R301–R303 | B2 의 ρ 기준 | 200 × s16 + 200 × s8 | window 사이 불안정 |
| M4 | Polish: 비교 quantity 와 외부 label (B5). NICE-TO-HAVE 이고 구현 전이다 (`RUN.sh` 는 M0–M3 만 받는다) | R401–R405 | 없음 | 별도 산정 | 다운로드, license |

## Compute and Data Budget
- Total estimated GPU-hours: (2,000 × s16 + 200 × s8) / 3,600. s16, s8 은 T = 16, 8 의 clip 당 초이며 오프라인 M0 가 target 서버 (H100 1 장) 에서 잰 timing.csv 평균으로 채운다 (미측정; 온라인 4090 의 값은 참고만 한다).
- GPU 시간 상한 규칙 (제안): 오프라인 하네스의 idea 당 상한 (48 GPU-h) 에서 이미 쓴 시간을 뺀 것의 95 % 를 위 예상이 넘으면, M1 의 clip 수 (1,000) 와 M2 · M3 의 clip 수 (200) 를 같은 비율로 줄인다. 표본 목록의 앞 n 개가 곧 크기 n 의 무작위 표본이므로 표본의 성질은 바뀌지 않는다. 줄인 수는 오프라인 M0 가 잰 clip 당 시간으로 정해 `results/budget.json` 에 적고, 본 측정 (M1–M3) 이 시작된 뒤에는 바꾸지 않는다. 0 이면 본 측정을 시작하지 않는다.
- Data preparation needs: 표본 1,000 clip (10.1 GB, 157 zip) 을 온라인 서버에서 `shells/jepa_score/online/00b_fetch.sh` 로 받는다. 기존 `utils_local/proxy/openvid_zip.py` 의 HTTP range 읽기와 크기·CRC32 확인을 그대로 쓰고, proxy 의 video 규칙으로 거르거나 다른 clip 으로 바꾸지 않는다 (무작위 표본으로 남도록. 읽히지 않는 clip 은 M0 census 에 나온다). 다운로드는 2026-11-14 에 사용자가 승인했다. 받은 clip 과 code, V-JEPA 2 checkpoint (3 파일, 1.3 GB) 를 오프라인 서버로 옮긴다.
- Human evaluation needs: 없음. major / minor sheet 는 눈으로 확인한다.
- Biggest bottleneck: T = 16 의 exact Jacobian. clip 하나에 K = 1,024 번의 backward 가 필요하고 J 는 float32 로 12.0 GiB 이다.

## Execution Environment (target server)
- Target server type: H100 (`ps/config.env` 의 `TARGET_SERVER`, 하네스 기본값. 2026-11-14 에 값을 출력해 확인)
- Base image (mapped from server type, ps/server_profiles.sh): `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214`
- Reference Dockerfile (format to follow): div_prf (`past_prj/div_DM/div_prf/Dockerfile`)
- Python / torch / CUDA inside the image: python 3.10 / torch 2.9.0+cu126 (base CUDA 12.4.1), `/ddiff-base/py3.10-torch2.9.0/.venv/bin/python`. GPU = 4x H100 80GB (`B_GPU_DESC`), idea 하나에 1 장.
- Ready-made image on the offline server: none (A100·H100)
- Extra packages this plan needs beyond the base (loosest versions that work): numpy, av, safetensors, pillow, pytest (`requirements.txt`, 판 고정 없음). torch 계열은 base 가 준다. transformers 와 torchvision 은 필요 없다 (V-JEPA 2 와 전처리는 `vjepa2_torch.py` 의 순수 torch).
- Image route: build run image `aris-ps-run_20261114_jepa:h100` FROM the base (`ps/stage_a.sh` 3.5–3.6: `ps/make_dockerfile.sh` → `ps/docker_delta.sh … build` → 그 image 안에서 smoke) → `ddiff diff <base> <image>` → tar (`runs/run_20261114_jepa/env/h100/`) → offline `ddiff load`. 2026-11-14 에 만들었다 (image 안 smoke 27 passed + 2 skipped, ddiff tar 131,833,250 bytes, 올리지 않음).
- Version risks: smoke 는 run image (python 3.10.12, torch 2.9.0+cu126, av 17.1.0) 와 4090 의 fallback image t35-v41 (python 3.13, torch 2.9.0+cu130, av 17.1.0) 에서 통과했다. target 조합 python 3.10 + torch 2.9.0 은 서버 밖 CPU 에서 확인했다 (python 3.10.20, torch 2.9.0, av 17.1.0, numpy 2.2.6: 단위 시험 26 passed + 2 skipped, transformers 4.57.6 을 더하면 28 passed. 작은 무작위 모델로 idea 폴더 모양에서 smoke → M3 를 끝까지 돌렸고, M0 의 기준값 대조는 차이 0). 3.11 이후 문법은 쓰지 않는다 (python 3.10 + torch 2.5.1 의 env vd 에서도 통과). GPU 수치는 M0 가 온라인 CPU 기준값 (`configs/ref_made.npz`) 과 대조한다 (허용 1e-2). frame 은 stream 의 색 tag 대로 RGB 로 바꾸고 uint8 로 resize 하므로, 8-bit yuv420p stream 에서는 PyAV 15 와 17 이 같은 byte 를 낸다. H100 base image 는 PATH 맨 앞의 `/root/.local/bin/env` 가 uv 의 PATH 설정 script 라 `env X=1 명령` 이 아무것도 실행하지 않고 0 으로 끝난다: 2026-11-14 run image 안 smoke 가 이것으로 실패해 (2 failed), v1.4 에서 shell 이 `env` 대신 bash 함수 `with_env` 를 쓰게 했고 시험도 그 `env` 를 PATH 맨 앞에 두고 돈다 (python 3.10 + torch 2.9.0 + transformers 4.57.6: 29 passed).

## Risks and Mitigations
- [Risk]: T = 16 이 24 GB 에 들어가지 않거나 clip 당 수 분이 걸린다.
- [Mitigation]: J 는 CPU RAM 에 두고 chunk 를 OOM 때 절반으로 줄인다. M0 의 T sweep 결과로 본 측정의 T 와 GPU 수를 정한다. 본 측정은 VRAM 이 큰 오프라인 서버 (H100 80GB) 에서 한다.
- [Risk]: 마지막 LayerNorm 때문에 singular value 하나가 구조적으로 0 이고, eps = 1e-6 바닥이 score 에 약 −13.8 을 더한다.
- [Mitigation]: clip 마다 eps 아래 개수를 기록하고, 저장한 singular value 로 그 하나를 뺀 score 를 GPU 없이 다시 계산해 순서가 유지되는지 본다.
- [Risk]: V-JEPA 2 에는 embedding 을 Gaussian 으로 만드는 항이 없어 density 해석의 가정이 검증되지 않았다.
- [Mitigation]: score 를 보정된 density 가 아니라 순서 quantity 로만 해석하고, B5 에서 Gaussian 점검을 한다.
- [Risk]: score 가 input complexity 를 따른다.
- [Mitigation]: B3 로 정량화하고, pixel 통계가 원본과 같은 reverse 비교 (B4) 를 주 증거로 둔다.
- [Risk]: 온라인 GPU 는 다른 연구원과 공유한다.
- [Mitigation]: 온라인은 M0 만 한다. GPU 가 빌 때까지 기다리고, 다른 process 가 보이면 clip 사이에서 멈췄다가 이어서 잰다.
- [Risk]: 읽을 수 없거나 짧은 clip 이 표본을 치우치게 한다.
- [Mitigation]: 제외한 수를 기록하고, 표본 목록이 앞에서부터 늘어나는 구조이므로 부족분은 다음 순위로 채운다.

## Final Checklist
- [x] Main paper tables are covered
- [x] Novelty is isolated
- [x] Simplicity is defended
- [x] Frontier contribution is justified or explicitly not claimed
- [x] Nice-to-have runs are separated from must-run runs
