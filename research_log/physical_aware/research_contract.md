# Research Contract: 주제 B (meeting 261105) — JEPA Score 를 physical plausibility reward 로

## Selected Idea
- **Description**: physical plausibility 를 VideoJEPA quantity 로 설계할 수 있는지 본다. 먼저 frozen V-JEPA 2 ViT-L 의 JEPA-SCORE 가 IntPhys 2 의 같은 scene 안 Possible 과 Impossible video 를 일관되게 가르는지 확인하고 (B1·B2), 가르면 그 quantity 를 LoRA reward 로 써 본다 (B3, 그 contrastive 판 B4).
- **Source**: `meetings/261105/TODO_LIST.md` 주제 B (B1–B4), `/ps-todo-to-flow` → `IDEA.md`
- **Selection rationale**: 교수님 미팅 261105 의 핵심 질문 N09 (reward model 설계). `/idea-discovery` 를 거치지 않음.

## Core Claims
1. C1: JEPA-SCORE 는 같은 scene 의 타당·위반 video 를 일관된 방향으로 가른다 (B2 판정 기준).
2. C2 (C1 이 예일 때만): 그 quantity 를 LoRA reward 로 쓰면 생성 video 의 physical plausibility 가 좋아진다 (B3).
3. C3: contrastive (+/−) reward 가 단일 score reward 보다 낫다 (B4).

## Method Summary
JEPA-SCORE = V-JEPA 2 ViT-L (vjepa2-vitl-fpc64-256) 마지막 LayerNorm 뒤 patch token 평균 f (K = 1,024) 의 입력 Jacobian J = ∂f/∂x 에 대한 Σ_k log max(σ_k, 1e-6). T = 16, fps = 4, center window, 256² crop, fp32. code 는 JEPA-OpenVid v1.4 (`utils_local/jepa_score`) 사본으로, 이 폴더만으로 돈다 (ORI_DIR 미지정 시 idea 폴더).

B2 는 scene 별 d = mean(타당) − mean(위반) 의 부호 검정과 video 단위 AUROC 로 판정한다. B3·B4 는 아직 설계안 단계이다 (EXPERIMENT_PLAN.md).

## Experiment Design
- **Datasets**: IntPhys 2 Main (1,012 video, CC BY-NC 4.0, 평가 목적만 → B1·B2 만 [사용자 확인 필요])
- **Baselines**: 없음 (B2 는 무작위 0.5 와 비교)
- **Metrics**: 부호 검정 p, AUROC
- **Key hyperparameters**: T = 16, fps = 4, window = center
- **Compute budget**: 4x H100 80GB 중 1 장, idea 당 48 GPU-h 상한. M0 = 1,012 × s16 (미측정)

## Key Decisions
- IntPhys 2 를 B1 data 로 (사용자 2026-11-14 06:27Z).
- 판정 방향 (타당이 높은지 낮은지) 은 미리 정하지 않고 크기만 본다 [가정].
- B2 문턱 p < 0.05, \|AUROC − 0.5\| ≥ 0.1 [가정].

## Status
- [x] Idea selected (TODO list)
- [x] M0·M1 pipeline 구현, smoke
- [ ] M0 실측 (H100)
- [ ] M1 판정
- [ ] B3·B4 설계 확정·구현
