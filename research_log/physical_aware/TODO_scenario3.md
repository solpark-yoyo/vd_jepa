# 시나리오 3 · 2. TODO list — 주제 B (2026-11-17)

<details><summary>Details: 범례</summary>

- 상태: ✓ 맞다 · ✗ 아니다 · ▶ 진행 중 · ○ 대기
- 괄호 = 서버 ID (code·폴더 이름)
- 세부는 각 항목 Details, loss 수식은 5. Online Results 의 B2
- 갱신: 2026-11-17 03:0x KST
</details>

<details><summary><b>B1: Full VJS 의 물리 타당성 구분</b> ✓ 같은 장면 짝에서만 맞다</summary>

구 B1·B2 · 20 짝 중 15 짝 (p 0.041) · 남은 것: H100 60 짝, T=16
</details>

<details><summary><b>B1a: 근사 VJS 의 물리 타당성 구분</b> ✗ 아니다</summary>

구 B6·B7·B6_main·B6_jsgd · 짝 방향 일치 65–70 % · Main js_gd 280/506 (짝 단위 p 0.018 은 같은 장면 두 짝을 독립으로 센 값; 장면 단위 p 0.21), 효과 없음에 가까움
</details>

<details><summary><b>B1b: 근사 VJS 개선 (js_gd k·q)</b> ✗ 아니다</summary>

구 B10 · 최고 k9 75 % (기준 80 %) · k≈768 이어야 통과 → 접음
</details>

<details><summary><b>[LoRA loss 설계] B2: LoRA fine-tuning</b> ▶ 7 loss 전체 비교 진행 중</summary>

- B3 · B3b · B4 · B5 ✓ 모두 아니다 (B5: 움직임만 줄어듦)
- B2c: base + λ·근사 VJS loss LoRA, VideoREPA 와 비교 (구 B9) ✓ 파이프라인 확인 · [eval] 평가기 (구 B8) ✓
- 전체 비교: baseline · base · videorepa · aprx_vjs · vjs_rw · vjs_rw_contrastive · vjs_draft, 평가 VideoREPA 기준 + PGML 기준 (EvalCrafter ViT-B/32)
</details>

<details><summary><b>B11: VJS 짝 판정 타당성 (생성 영상)</b> ▶ code·리뷰 → GPU</summary>

같은 prompt 짝에서 VJS 와 VideoPhy PC 의 승패가 같은가 · 판정 = 짝 일치 ≥ 60 % (p<0.05), 최고/최저 짝 ≥ 60 %
</details>

<details><summary><b>[LoRA loss 설계] B12: VJS-DPO LoRA</b> ○ B11 통과 시</summary>

Full VJS 로 고른 선호 짝 → Flow-DPO · base·VideoREPA 와 VideoPhy PC 비교
</details>

<details><summary><b>H100 offline</b> ○</summary>

B1 60 짝 · B2 전체 비교 · B12 · VideoPhy 344 prompt
</details>

<details><summary><b>A5: VJS inference-time guidance</b> ✗ 아니다 (참고) → 버그 수정판 재실행 대기</summary>

주제 A TODO, 이 세션 담당 · guidance 가 다음 step 에서 지워지던 버그 수정
</details>

<details><summary>보류: log-det 근사</summary>

작은 σ 포함, js_gd 범위 밖
</details>

<details><summary>이름 대응표 (code·폴더 이름은 그대로)</summary>

B1 = B1·B2 · B1a = B6·B7·B6_main·B6_jsgd · B1b = B10 · B2c = B9 · [eval] = B8
</details>
