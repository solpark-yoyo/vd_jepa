# Experiment Plan — 주제 B (meeting 261105): JEPA Score 를 physical plausibility reward 로

**Problem**: physical plausibility 를 VideoJEPA quantity 로 설계할 수 있는가 (상위 질문 N09). 먼저 frozen V-JEPA 2 의 JEPA-SCORE 가 물리적으로 타당한 video 와 위반 video 를 가르는지 보고 (B1·B2), 가르면 그 quantity 를 LoRA reward 로 쓴다 (B3·B4).
**Method Thesis**: 같은 IntPhys 2 scene 안에서, frozen V-JEPA 2 ViT-L 의 JEPA-SCORE (mean-token embedding 의 입력 Jacobian 에 대한 Σ log σ_k, 값만 측정) 는 Possible 과 Impossible video 사이에 일관된 방향의 차이를 보이고, M1 에서 고정한 그 방향이 reward 의 부호가 된다.
**Date**: 2026-11-14 · **Source**: `IDEA.md` (TODO B1–B4), `refine-logs/FINAL_PROPOSAL.md` (Codex 3 round, 6.95/10, REVISE)

> 고정 조건: B1·B2 는 학습 없음 (parameter frozen, score 의 gradient 를 쓰지 않음). IntPhys 2 는 CC BY-NC 4.0 "평가 목적만" → B1·B2 에만, B3·B4 학습에는 쓰지 않음 **[사용자 확인 필요]**. 측정은 오프라인 H100. 수치 문턱은 제안값 **[가정]**, M1 시작 전에 사용자 확정.

## Milestones (TODO 하나 = shell 하나)
| milestone | TODO | shell | 판정 기준 | 조건 |
|---|---|---|---|---|
| M0 | B1 `실험 구축` 물리 타당·위반 video 집합 + JEPA-SCORE pipeline | `shells/run_B1.sh` (`RUN.sh M0`) | 두 집합 모두 video 별 score 가 나옴 | - |
| M1 | B2 `검증 실험` JEPA Score ↔ physical plausibility | `shells/run_B2.sh` (`RUN.sh M1`) | 부호 검정 p < 0.05 이고 \|AUROC − 0.5\| ≥ 0.1 이고 두 방향이 같음 [가정] | - |
| M2 | B3 `아이디어 설계` JEPA quantity 를 LoRA reward 로 | `shells/run_B3.sh` (`RUN.sh M2`) | fine-tuning 후 physical plausibility 개선 | **M1 예일 때만** + 오프라인 평가기 있음 |
| M3 | B4 `아이디어 설계` contrastive (physical +, 위반 −) reward | `shells/run_B4.sh` (`RUN.sh M3`) | contrastive 의 개선 폭이 더 큼 | M2 다음 |

상태 (2026-11-14): M0·M1 구현됨 (Codex refine 반영). M2·M3 은 **아직 구현 없음** (shell exit 4): 설계안은 아래, 평가기·생성 model 은 다음 미팅에서 확정.

## Claim Map
| Claim | Why It Matters | Minimum Convincing Evidence | Linked Blocks |
|-------|-----------------|-----------------------------|---------------|
| C1 (primary): JEPA-SCORE 는 같은 scene 의 Possible·Impossible 을 일관된 방향으로 가른다 | reward 의 재료가 되려면 plausibility 와 대응해야 함 (N12a) | complete quartet 에서 부호 검정 p < 0.05, \|AUROC − 0.5\| ≥ 0.1, 두 방향 일치; 짝 순위 정확도 + scene bootstrap CI | B1, B2 |
| C2 (조건부): 그 reward 로 LoRA 하면 생성 video 의 물체 지속성 실패가 줄어든다 | 실용성 (N10, N12c) | 같은 cache 의 unweighted LoRA 대비 persistence 실패율 감소 (prompt bootstrap CI) | B3 |
| C3 (조건부): contrastive reward 가 단일 score 보다 낫다 | N12d | 같은 eligible 후보에서 B3 대비 개선 폭이 더 큼 | B4 |
| Anti-claim: 차이는 물리 위반이 아니라 겉모습·움직임 양·사건 위치 때문 | 참이면 plausibility quantity 가 아님 | 같은 짝 분석을 pixel 통계에 했을 때 같은 방향·크기; 방향이 condition 마다 뒤집힘 | B2 (보조) |

한계 (미리 적음): B2 가 예여도, predictor surprise (V-JEPA 2 predictor) 와의 같은 frame 비교 전에는 "encoder-only score 에 대한 예비 증거" 로만 결론 낸다 (predictor 가중치·code 가 오프라인에 아직 없음).

## Experiment Blocks

### Block B1 (M0): IntPhys 2 타당·위반 집합과 JEPA-SCORE 측정
- Claim tested: C1 의 전제
- Dataset: IntPhys 2 `Main` 1,012 video = 253 scene × {1_Possible, 1_Impossible, 2_Possible, 2_Impossible} (2026-11-14 받아서 확인: 타당 506 · 위반 506; condition solidity 292 · permanence 240 · immutability 240 · continuity 240; Camera Fixed 416 · Moving 596; Difficulty Easy 104 · Medium 400 · Hard 336 · Unknown 172). 512², 60 fps, 635–938 frame (Debug 는 모두 636 = 약 10.6 s; Main 에 길이가 다른 짝 61 개 — code review 확인). `Debug` 60 video 는 시험용, `HeldOut` 은 label 없어 쓰지 않음.
- Steps (`full_vjs_measurable_intphys.sh`): ① 목록 (`b1_list.py`: video, label, scene, pair) ② 위반 시점 대리값 (`b1_coverage.py`, CPU: 같은 짝의 두 render 차가 처음 바닥보다 뚜렷이 커지는 frame 이 측정 window 안인지) ③ JEPA-SCORE (`utils_local/jepa_score/measure.py` v1.4; V-JEPA 2 ViT-L, T = 16, fps = 4 (공식 규칙: 간격 = ceil(60) // 4 = 15, clip 길이 240 frame 안에서 linspace 로 16 frame → 실제 간격 15–16, 예 636 frame 이면 [198, 214, …, 437]), center window ≈ 4 s, 256² crop, fp32, batch 1, 이어 하기).
- 순서: Debug 시험 (`SPLIT=Debug LIMIT_SCENES=2`, 8 clip) → clip 당 초 s16·peak VRAM, model 이 본 frame 의 contact sheet (`topk_video.py --ns 4 --sheet_frames 16`) 를 사람이 확인 → Main. 예산이 모자라면 측정 전에 **condition 층화·고정 seed 의 scene 부분 표본** (`N_SCENES`, `SCENE_SEED`) 으로 하고 "Main subset" 으로 표시.
- 실행 시간 상한: `B1_MAX_HOURS` (기본 18 GPU-h). 넘으면 멈추고 `results/B1.json` 에 "중단" + 개수, 같은 명령으로 이어짐.
- Metrics: 집합별 score 수, non-finite 수, eps 아래 singular value 수, clip 당 시간·peak VRAM, coverage 요약.
- Success criterion: 두 집합 모두 video 별 score 가 나옴 (`scored_possible > 0` 이고 `scored_impossible > 0`).
- Failure interpretation: data 경로·decode·VRAM 문제 → 고친 뒤 이어서.
- Debug 에서 확인한 것 (2026-11-14, CPU): coverage 30 짝 중 window 안 19 · 뒤 4 · 앞 0 · 뚜렷한 차 없음 7 (대리값이지 확인된 가시성은 아님).
- Priority: MUST-RUN

### Block B2 (M1): JEPA Score 가 physical plausibility 와 대응하는가
- Claim tested: C1 대 Anti-claim
- 대상: 네 identity 가 모두 유한 score 인 complete quartet 만.
- Metrics (`b2_compare.py`, CPU): scene 별 d = mean(타당) − mean(위반) 의 양쪽 부호 검정 p 와 방향, video AUROC 와 방향, 짝 순위 정확도 P(score 타당 > score 위반) + scene bootstrap 95 % CI.
- **판정**: 예 = p < 0.05 이고 \|AUROC − 0.5\| ≥ 0.1 이고 두 방향이 같음 → `reward_sign` 고정. 방향은 미리 정하지 않음.
- 보조 (사전 등록, 판정에 안 씀): window 안 짝만의 정확도, condition 별 부호 비율, pixel 통계 (frame_diff, png_bpp, grad_mag, luma) 의 같은 짝 분석, 저장된 spectrum 에서 가장 작은 singular value 를 뺀 score 의 순위 안정성.
- Failure interpretation: 아니오 = 이 관측 조건 (T = 16, 4 fps, center window, 256² crop) 의 JEPA-SCORE 는 IntPhys 2 의 물리 위반을 가르지 못함 → M2·M3 시작 안 함. N12b 에는 "이 조건에서는 아니오" 로 보고. 다음 후보: predictor surprise.
- Priority: MUST-RUN

### Block B3 (M2, M1 예일 때만): JEPA quantity 를 LoRA reward 로 — 설계, 구현 전
- 후보 cache: 생성 model (후보 Wan2.2-TI2V-5B), IntPhys 2 가 아닌 학습 prompt, prompt 당 후보 J 개; reward r = reward_sign · S(x).
- 목적 함수: L = Σ_p Σ_j softmax_j(r_pj / τ) · L_gen(x_pj, p; θ_LoRA) (가중치 detach, prompt 안에서만 softmax). 대조: 같은 cache 의 unweighted LoRA (같은 update 수), frozen generator.
- 평가 (사전 등록): held-out 통제 prompt 에서 물체 지속성 실패율 (prompt bootstrap CI). 평가기 = 오프라인 detector + tracker 로, frame 마다 observed / occluded / absent / missed 상태 (관측 검출과 tracker 예측을 구분, 신뢰도 문턱 고정) 와 움직임 기준; 지속·사라짐·가림·정지 예시 몇 개로 먼저 검증. 지속성만 잼 (solidity·충돌은 아님). **오프라인 평가기가 없으면 M2 는 "막힘" 으로 보고.**
- 전이 확인 (학습 전): cache 의 미리 정한 일부에서 prompt 안 성공·실패 순위 정확도를 informative prompt ≥ 20 개로 평균, prompt bootstrap CI → chance 위면 진행, 아래면 멈춤 ("reward 가 생성 video 로 옮겨가지 않음"), CI 가 chance 를 걸치면 판단 보류 (사용자 결정).
- J, τ, LoRA rank·target, step, clip 형식은 아래 예산 줄에 맞게 M2 설계 때 정함.
- Success criterion: 예 = unweighted LoRA 대비 실패율 감소 / 아니오 = 개선 없음과 그 원인 (원리적 / 실용적).
- Priority: NICE-TO-HAVE (P1, 조건부)

### Block B4 (M3): contrastive (physical +, 위반 −) reward — 설계, 구현 전
- Eligible: 고정 camera, 물체 track 이 끝까지 관측으로 이어지고 개입 frame t 에서 가려지지 않음, 지울 pixel 의 물체 없는 관측이 충분함.
- 음성: t 부터 물체 pixel 을 그 clip 자신의 배경으로 채움. 대조: 같은 mask·채우기를 물체 궤적은 그대로 둔 채 비슷한 배경 영역에 적용 (identity 가 아닌 편집); 그 margin 이 미리 정한 범위를 넘으면 M3 은 "판단 불가".
- r = reward_sign · [S(x⁺) − S(x⁻)]; B3 와 B4 는 **같은 eligible 후보** 에서 비교 (필요하면 B3 를 그 후보로 다시).
- Success criterion: 예 = 개선 폭이 B3 보다 큼 / 아니오 = 차이 없음.
- Priority: NICE-TO-HAVE (P1, 조건부)

## Run Order and Milestones
| Milestone | Goal | Runs | Decision Gate | Cost | Risk |
|-----------|------|------|---------------|------|------|
| M0 | B1 | Debug 시험 → (contact sheet 확인) → `bash RUN.sh M0` (Main 또는 층화 부분 표본) | 두 집합 모두 score | 시험 ≤ 1 GPU-h + B1 ≤ 18 GPU-h | s16 이 크면 부분 표본 |
| M1 | B2 | `bash RUN.sh M1` | p · AUROC · 방향 일치 | CPU 수 초 | 사건이 window 밖 |
| M2 | B3 (M1 예일 때만) | `bash RUN.sh M2` (구현 전, exit 4) | 평가기 있음 → 전이 확인 → unweighted LoRA 대비 개선 | ≤ 15 GPU-h | 평가기 부재 |
| M3 | B4 | `bash RUN.sh M3` (구현 전, exit 4) | 대조 편집 margin 이 범위 안 → B3 대비 개선 | ≤ 5 GPU-h | 편집 artifact |

## Compute and Data Budget
| 줄 | GPU-h |
|---|---|
| 시험 (Debug 8 clip + contact sheet) | 1 |
| predictor surprise 비교 (B2 예이고 자산이 있을 때) | 4 |
| B1 Main / 층화 부분 표본 (`B1_MAX_HOURS`) | ≤ 18 |
| B3 생성·scoring·weighted LoRA·대조·평가 (+ B4 eligible 로 다시) | ≤ 15 |
| B4 음성·scoring·LoRA·평가 | ≤ 5 |
| 여유 | 5 |
| **합** | **≤ 48** (`B_MAX_GPU_HOURS_PER_IDEA`) |
- 시험과 비교 몫을 먼저 빼고 B1 표본 크기와 B3 cache 크기를 정한다. 줄에 안 들어가는 단계는 "실행 안 함" 으로 보고 (몰래 줄이지 않음).
- s16 (T = 16 clip 당 초) 은 미측정: exact Jacobian 은 clip 당 1,024 backward, J 는 float32 12 GiB (CPU RAM 에 둠). 1,012 × s16 > 18 h 이면 부분 표본.
- Data: IntPhys 2 를 온라인 서버 `vd/ori_vd_0/datasets/IntPhys2` 에 받음 (1,816,895,795 bytes). 오프라인에는 따로 받아야 함 → `DATA_MISSING: facebook/IntPhys2` (license 로 우리 HF 에 올리지 않음).
- Weights: `ParkSol/ori_vd_jepa` (내 HF, 오프라인 서버에 있음). B3 의 생성 model·평가기는 M2 설계 때.

## Execution Environment (target server)
- Target server type: H100 (`ps/config.env` 의 `TARGET_SERVER`, 2026-11-14 출력으로 확인)
- Base image (ps/server_profiles.sh): `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214`
- Reference Dockerfile: div_prf (`past_prj/div_DM/div_prf/Dockerfile`)
- Python / torch / CUDA inside the image: python 3.10 / torch 2.9.0+cu126 (base CUDA 12.4.1), `/ddiff-base/py3.10-torch2.9.0/.venv/bin/python`. GPU = 4x H100 80GB (`B_GPU_DESC`), idea 하나에 1 장.
- Ready-made image on the offline server: none (A100·H100). 이 run 은 새로 build 하지 않고 JEPA-OpenVid 의 run image `aris-ps-run_20261114_jepa:h100` 을 재사용 (사용자 2026-11-14 07:29Z; `/ps-1st-build-idea` step 6 REUSE: 그 image 의 freeze 와 requirements.txt 대조 OK, image 안 smoke 통과). 반입: HF `ParkSol/aris-ps` 의 `ddiff/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz` → `ddiff load`.
- Extra packages beyond the base: numpy, av, safetensors, pillow, pytest (`requirements.txt`, 판 고정 없음). torch 계열은 base 가 줌. transformers·torchvision 불필요.
- Version risks: H100 base 의 `/root/.local/bin/env` 는 uv 의 PATH script 라 `env X=1 cmd` 가 아무것도 실행하지 않음 → `shells/_todo_common.sh` 의 `env()` 함수 (`/usr/bin/env` 직접 호출) 로 피함. 3.11+ 문법 없음.

## Risks and Mitigations
- [Risk] 위반 사건이 center window 밖 → [Mitigation] coverage 대리값 + contact sheet 확인, window 안 짝 정확도를 보조로 보고. "아니오" 는 이 관측 조건에 대한 결론으로 한정.
- [Risk] score 가 complexity·motion 을 따름 → [Mitigation] 같은 scene 짝 비교가 주 판정, pixel 통계 짝 분석을 같이 보고.
- [Risk] 예산 초과 → [Mitigation] 시험으로 s16 측정 → 층화 부분 표본, `B1_MAX_HOURS`.
- [Risk] license → [Mitigation] IntPhys 2 는 평가에만 [사용자 확인 필요].
- [Risk] B3 평가기가 오프라인에 없음 → [Mitigation] M2 "막힘" 으로 보고, 다음 미팅에서 결정.

## 열린 질문 (IDEA.md 그대로 유지)
- B1 data = IntPhys 2 (사용자 결정 2026-11-14 06:27Z). CC BY-NC 4.0 → B1·B2 (평가) 에만, B3·B4 (LoRA 학습) 에는 쓰지 않음 **[사용자 확인 필요]**. 반입 대상 `DATA_MISSING`.
- B2 판정 문턱 (p < 0.05, \|AUROC − 0.5\| ≥ 0.1, 방향 일치) **[가정]**.
- B3 생성 model·오프라인 평가기 (detector + tracker)·J·τ·LoRA 설정 **[미정, 다음 미팅]**.
- predictor surprise 비교용 V-JEPA 2 predictor 반입 여부 **[미정]**.

## Final Checklist
- [x] Main tables are covered (B1, B2)
- [x] Must-run (B1, B2) and conditional / not-yet-implemented (B3, B4) are separated
- [x] Budget closes at 48 GPU-h with a reserve
- [ ] B2 문턱, B3·B4 설계·평가기는 사용자 확정 전

## Details
- milestone 대응: B1 → M0, B2 → M1, B3 → M2 (M1 예일 때만), B4 → M3 (`/ps-todo-to-flow` 규칙: `실험 구축` = M0).
- 계획 형식: ARIS `/experiment-plan`, 입력 = `/research-refine-pipeline` 의 `FINAL_PROPOSAL.md` (Codex gpt-6-astra xhigh 3 round: 5.75 → 6.75 → 6.95, REVISE; `REVIEW_SUMMARY.md`, `score-history.md`).
- 갱신: 2026-11-14 (2-4 plan book, refine 반영).
