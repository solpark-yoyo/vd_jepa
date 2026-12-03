# 나중 아이디어 (2026-11-17, 사용자와 정리)

## I1. VJS-DPO: VJS 를 "같은 prompt 안 짝 판정기" 로 써서 Flow-DPO LoRA

**한 줄**: VJS 는 절대값으로는 타당/위반을 못 가르지만 (AUROC 0.52) 같은 장면 짝에서는 가른다 (15/20, p 0.041, B7) → 미분 loss 대신 선호 짝 (prompt, chosen, rejected) DB 를 만들어 Flow-DPO 로 학습.

- 왜 DPO (GRPO 아님)
  - 짝의 승패만 씀 = VJS 가 믿을 만한 정보만 씀
  - 정확 VJS (4090 58 s/video) 를 DB 만들 때 한 번만 → 근사 VJS 문제 (B7·B10: 짝 방향 못 따름, 차이는 작은 σ 쪽) 회피
  - 데이터 고정 → 보상 해킹 (B5: 움직임 줄이기) 위험 낮음
- 짝 만들기 두 갈래
  - ① 생성물 짝: 같은 prompt G 개 생성 (seed 만 다름) → VJS 최고/최저. 위험: 장면·움직임 차이 → u_mag 맞춘 짝 + margin 필터
  - ② 위반 짝: 원본 vs 같은 영상에 물리 위반을 넣은 것 (역재생·순간이동·멈춤·사라짐) → IntPhys 2 와 같은 구조, VJS 는 검증기
- loss: L = −log σ(β·[(e_ref(x_l) − e_θ(x_l)) − (e_ref(x_w) − e_θ(x_w))]) (e = flow matching 오차)
- 순서
  1. B11 (먼저): 생성 짝에서 VJS 승패 = VideoPhy PC 승패? + 위반 4 종에서 VJS 가 원본을 높게 주는가 (4090, prompt 20 × 4)
  2. B12: VJS-DPO LoRA → B9 틀 (baseline · base · VideoREPA · vjs_dpo) 로 VideoPhy·VideoPhy-2 비교
  3. 효과 있으면 iterative DPO (학습된 모델로 다시 생성·짝) → VJS 가 빨라지면 GRPO 검토
- 전제: B11 에서 VJS 와 VideoPhy PC 의 짝 방향이 맞지 않으면 DPO 해도 eval 이 안 오름.

관련: PROXY_PIPELINE.md 3 단계 (학습) 의 대안. B7 (짝 비교), B10 (근사 한계).
