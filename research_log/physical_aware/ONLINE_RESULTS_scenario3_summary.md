# 시나리오 3 · 5. Online Results — V-JEPA (VJS) 관련 (2026-11-17, online 4090 작은 config)

**한 줄 결론**: 정확 VJS 는 같은 장면 짝 안에서만 물리 타당 영상을 고른다. 근사 VJS 는 이를 재현하지 못해, VJS 를 loss 로 쓴 학습·guidance 는 효과가 없거나 움직임만 줄였다. 다음은 VJS-DPO (I1).

<details><summary><b>B1: Full VJS 의 물리 타당성 구분 (구 B1·B2)</b></summary>

- 가설: Full VJS 로 물리적으로 타당한 영상을 구분할 수 있다.
- 실험 결과: 같은 장면의 타당/위반 20 짝 중 15 짝에서 Full VJS 가 타당 쪽을 더 높게 줌. 값 하나로는 구분 못 함.
- 결론: **같은 장면 짝 안에서는 맞다, 값 하나로는 아니다**. 근거: 같은 장면 안 타당 − 위반 차이는 평균 +27 정도.

<details><summary>Details: datasets·설정</summary>

- 통계: 짝 비교 부호 검정 p 0.041, Wilcoxon p 0.014. 값 하나로 분류하면 AUROC 0.52 (장면 평균을 빼면 0.74).
- 원값: VJS 는 장면 내용에 따라 −1000~1500 으로 크게 달라짐 (장면 사이 차이 ≫ 타당/위반 차이 +27) → 값 하나로는 구분이 안 되는 이유.
- Dataset: IntPhys 2 Main split (CC BY-NC 4.0, 평가에만 사용). 장면 하나에 타당 2 · 위반 2 (complete quartet). 물리 조건 4 종: continuity · immutability · permanence · solidity.
- B1 (측정): Main 앞 2 장면 = 8 video. 영상당 58 s, 9.2 GB. resume 확인.
- B2 (구분, 소표본): B1 의 4 짝. 차이 +51.7, −22.9, −373.2, +544.7 (p 1.0) → 표본이 작아 B7 에서 다시 봄.
- B7 의 정확 VJS: condition 층화 10 장면 (continuity 3 · immutability 2 · permanence 2 · solidity 3) = 20 짝 · 40 video.
- VJS 설정: V-JEPA 2 ViT-L (vjepa2-vitl-fpc64-256), T=8 frame · 4 fps · center window, Full VJS = Jacobian 의 log σ 1024 개 합.
</details>

<details><summary><b>B1a: 근사 VJS 의 물리 타당성 구분 (구 B6·B7, B6_main)</b></summary>

<details><summary>B6: 근사 VJS 구분 확인 (소표본)</summary>

- 보이고자 하는 바: 근사 VJS 만으로도 타당/위반을 가른다.
- 실험 결과: 18 video. 근사 대 정확 Spearman 0.74–0.83, 짝 5–6/9.
- 결론: **아니다**. 근거: 짝 비교가 우연 수준.
</details>

<details><summary>B6_main: 근사 VJS Main 전체</summary>

- 보이고자 하는 바: 표본을 1,012 video 로 늘리면 근사 VJS 가 가른다.
- 실험 결과: k=8 506 짝 중 262 (p 0.45), AUROC 0.51–0.52. permanence 종류만 약하게 타당 쪽.
- 결론: **아니다**. 근거: 큰 표본에서도 우연과 구별 안 됨.
</details>

<details><summary>B7: 근사 VJS 타당성 (그룹별 20)</summary>

- 보이고자 하는 바: (1) 정확 VJS 가 타당/위반을 가른다 (2) 근사 VJS (js_gd rSVD top-k) 가 정확 VJS 의 경향·순서를 따른다.
- 실험 결과:
  - 정확 VJS: 20 짝 중 15 짝에서 타당 > 위반 (부호 p 0.041, Wilcoxon p 0.014). 값 하나로 분류하면 AUROC 0.52, 장면 평균을 빼면 0.74.
  - 근사 VJS (k=3·8·16): 짝 9–12/20 (p ≥ 0.50), 정확과 짝 방향 일치 0.65–0.70, 그룹 안 순서 Spearman 0.78–0.92 (장면 평균 빼면 0.46–0.61).
- 결론:
  - (1) **같은 장면 짝 안에서는 맞다, 값 하나로는 아니다**. 근거: 짝 p 0.041 vs AUROC 0.52. VJS 는 장면 내용에 따라 −1000~1500 으로 흔들리고 타당/위반 차이는 +27.
  - (2) **아니다**. 근거: 짝 방향 일치 0.70 이하, 근사는 장면 사이 순서만 따라감.
</details>

</details>
</details>

<details><summary><b>B1b: 근사 VJS 개선 — js_gd 범위 k·q (구 B10)</b></summary>

- 가설: js_gd 의 k·q 를 바꾸면 근사 VJS 가 Full VJS 의 짝 판정을 따른다 (짝 방향 일치 ≥ 80 %, 같은 경향).
- 실험 결과: B7 의 40 video, eps 1e-4 · p 2. 가장 좋은 k9·q2 도 짝 방향 일치 0.75, 짝 14/20 (p 0.115). k3·q2 / k3·q4 / k16 / k64 는 0.65, k32 는 0.70. 그룹 안 순서 Spearman 은 k 가 클수록 오름 (0.77 → 0.94) 이지만 장면 평균을 빼면 0.36–0.77. scene 정규화도 모두 아니오. 시간 1.2 (k3) – 14.3 (k64) s/video, 6.4–8.2 GB.
- 결론: **아니다**. 근거: 6 arm 모두 기준 미달. 정확 top-k 기준선 (rSVD 가 완벽할 때의 값) 도 k ≤ 512 에서 미달, k=768 에서 처음 통과 → 짝 차이는 작은 σ 쪽에 있어 js_gd 범위의 top-k 로는 잡히지 않음.
</details>

<details><summary><b>[LoRA loss 설계] B2: LoRA fine-tuning (구 B3·B3b·B4·B5·B9)</b></summary>

- 가설: VJS 를 학습 신호 (reward 가중 · 근사 gradient · contrastive reward) 로 LoRA 를 학습하면 생성 영상의 Full VJS 가 오른다.
- 실험 결과: reward 가중은 3/4 오름 (+74.5, p 0.625), 근사 gradient (DRaFT) 는 1/4 (−68.3), contrastive 는 VJS 4/4 오름이지만 contrastive reward 는 1/4.
- 결론: **아니다**. 근거: 근사를 올려도 Full VJS 는 안 오르고, 오른 경우도 유의하지 않음 (4 video · 2 step).
- 학습 뒤 평가: B5 (학습 안 한 prompt 10 짝) 는 VJS 는 올랐지만 움직임이 줄어든 효과 (u_mag −0.65, p 0.021). B9 (baseline·base·VideoREPA·근사 VJS loss 비교) 는 파이프라인만 확인, 짝 2 개라 판단 불가.

<details><summary>[LoRA loss 설계] B3: VJS 가중 reward LoRA</summary>

- 보이고자 하는 바: VJS 를 reward 로 가중한 LoRA 가 생성 영상의 VJS 를 올린다.
- 실험 결과: 정확 VJS 4 중 3 오름, 평균 +74.5 (p 0.625).
- 결론: **약한 경향, 판단 못 함**. 근거: 4 video, 2 step.
</details>

<details><summary>[LoRA loss 설계] B3b: VJS 미분 LoRA (DRaFT)</summary>

- 보이고자 하는 바: 근사 VJS 를 LoRA 에 직접 역전파하면 정확 VJS 가 오른다.
- 실험 결과: 근사 S_k 는 올렸지만 정확 VJS 는 4 중 1 만 오름, 평균 −68.3.
- 결론: **아니다**. 근거: 근사를 올려도 정확은 내려감 (B7 의 근사 한계와 같은 원인).
</details>

<details><summary>[LoRA loss 설계] B4: contrastive VJS reward LoRA</summary>

- 보이고자 하는 바: score(v) − score(시간 섞은 v) 를 reward 로 쓰면 시간 구조가 좋아진다.
- 실험 결과: VJS 자체는 4/4 오름 (+245.3), contrastive reward 는 1/4 (−15.5).
- 결론: **아니다**. 근거: 시간 구조 쪽 점수는 오르지 않음.
</details>

<details><summary>[LoRA loss 설계] B2c: base + λ·근사 VJS loss LoRA, VideoREPA 와 비교 (구 B9)</summary>

- 평가: VideoREPA 기준 (VideoPhy SA·PC, VideoPhy-2) + PGML 기준 (LPMC, PGML translation, u_mag, CLIP temporal·text; EvalCrafter ViT-B/32). 지금 7 loss 전체 비교를 이 두 평가로 진행 중.
- 보이고자 하는 바: 같은 data·step·seed 로 baseline·base·VideoREPA·근사 VJS loss LoRA 를 VideoPhy 로 공정 비교하는 파이프라인이 돈다.
- 실험 결과: 학습 → 생성 → VideoPhy·VideoPhy-2·정확 VJS·u_mag → 짝 검정까지 끝까지 동작. online 짝 2 개.
- 결론: **파이프라인은 맞다, 효과는 판단 못 함**. 근거: 짝 2 < 6. 재학습·offline 은 허가 대기.

<details><summary>[eval] PGML 기준 평가 (구 B5, B2e 병합)</summary>

- 보이고자 하는 바: VJS LoRA 가 물리 타당성 (PGML 지표) 을 올린다.
- 실험 결과: 10 짝. VJS +145.5 (p 0.11), 움직임 u_mag −0.65 (p 0.021), PGML·LPMC 는 나빠짐, CLIP Temporal 만 오름.
- 결론: **아니다**. 근거: 영상이 덜 움직여서 점수가 바뀐 것 (움직임 감소 효과).
</details>

<details><summary>[eval] VideoREPA 기준 평가기 (구 B8)</summary>

- 보이고자 하는 바: VideoPhy (SA·PC)·VideoPhy-2 공식 평가 (VideoREPA code) 를 우리 환경에서 그대로 돌린다.
- 실험 결과: 4090 에서 동작. 실제 영상에 맞는 설명 0.5–0.95, 틀린 설명 ~0 (VideoPhy-2 는 5 대 3–4). 가중치는 safetensors 로 변환해 949/949 대조.
- 결론: **맞다**. 근거: 맞는/틀린 설명을 뚜렷이 가름.
</details>
</details>
</details>

<details><summary><b>A5: VJS inference-time guidance (주제 A)</b></summary>

- 보이고자 하는 바: 생성 중 latent 에 근사 VJS gradient 를 걸면 정확 VJS 가 오른다 (LoRA 없음).
- 실험 결과: 정확 VJS 2 중 0 오름, 평균 −11.4.
- 결론: **아니다 (참고용)**. 근거: 근사 gradient 가 정확 VJS 를 올리지 못함.
</details>

영상: https://claude.ai/artifact/2LJJMMYKCEvWrDHdieit9T (절 #b3 #b3b #b4 #b5 #b9 #a5; IntPhys 2 실험은 라이선스로 영상 없음)

## 다음
- I1 VJS-DPO: 정확 VJS 로 같은 prompt 안 (chosen, rejected) 짝 DB → Flow-DPO LoRA. 먼저 B11 (VJS 짝 승패 = VideoPhy PC 승패?) 확인. (IDEAS_LATER.md)
- H100 offline B7 (60 짝, T=16) 로 짝 구분 재확인.
