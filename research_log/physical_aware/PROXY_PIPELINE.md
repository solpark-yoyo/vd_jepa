# 물리적 타당성 proxy 검증 파이프라인 (사용자 지정, 2026-11-16 23:07 KST)

## 목표
VD (video diffusion) 의 물리적 타당성을 **LoRA fine-tuning** 으로 개선하는 탑티어 논문.
핵심 = "physical plausibility proxy 가 타당한지 확인하는 파이프라인" 을 만드는 것. VJEPA-SCORE (VJS) 는 그 첫 proxy.

## 파이프라인 (proxy 하나를 넣으면 끝까지 도는 순서)
| 단계 | 질문 | 지금 VJS 판 TODO | 통과 기준 |
|---|---|---|---|
| 1. 구분력 | proxy 가 물리 타당 / 위반 video 를 가르는가 (IntPhys 2, scale up) | B1: 그룹별 VJS 측정, B2: 그룹별 점수 구분 확인, B7: 근사 VJS 타당성 (그룹별 20) | 짝 부호 검정 p<0.05, \|AUROC−0.5\|≥0.1, 두 방향 일치 (histogram 으로도 확인) |
| 2. 근사 | 미분 가능한 (싼) 근사가 proxy 의 트렌드·순서를 따르는가 | B6, B6_main, B7 (rSVD top-k) | 타당 안 Spearman ≥ 0.8, 짝 방향 일치 ≥ 80 %, 트렌드 결론이 같음 |
| 3. 학습 | proxy 를 LoRA 보조 loss 로 (L = L_base + λ·L_proxy) | B3c: VJS 보조 loss LoRA, B9: LoRA loss 비교 | 학습 loss_curve, resume, 같은 data·step·seed (VideoREPA arm 도 같은 data·step·seed 로 재학습해 4 단계의 기준으로 씀) |
| 4. 평가 | LoRA 뒤 VD 의 물리적 타당성이 오르는가 | B8: VD 물리 타당성 평가기 (VideoPhy SA·PC, VideoPhy-2; VideoREPA 와 같은 평가 code) + 정확 proxy + 움직임 (u_mag) 보정 | 우리 proxy LoRA − VideoREPA (같은 data·step·seed·평가) 의 VideoPhy PC 짝 차이 > 0 (p<0.05), SA 유지, u_mag 보정 뒤에도. (사용자 규칙 2026-11-17: base·baseline 대비만으로는 부족, SOTA baseline VideoREPA 를 정량으로 이겨야 함; − base·− baseline 은 2 차 줄. 구현 `b9_table --verdict_ref videorepa`, VJS loss arm 중 하나라도 이기면 예) |

가장 좋은 경우: (1) proxy 가 타당성을 구분 (2) 근사가 proxy 트렌드를 따름 (3) proxy LoRA 가 VideoREPA LoRA 보다 eval 이 좋음 (base LoRA 대비는 참고).
1·2 가 안 되어도 3·4 는 돌려 볼 가치가 있음 (해석은 달라짐).

## 비교 대상 (baseline, 같은 바탕 모델·data·step)
- baseline (학습 없음), base_lora (flow matching 만)
- **VideoREPA** (NeurIPS 2025; TRD 보조 loss + LoRA, teacher VideoMAEv2 / V-JEPA 2; github aHapBean/VideoREPA)
- **PHANTOM** (CVPR 2026; Physics-Infused Video Generation via Joint Modeling of Visual and Latent Physical Dynamics)
- 바탕 모델: Wan2.2-TI2V-5B 먼저, Wan 에서 좋으면 CogVideoX-5B (VideoREPA·PHANTOM 표와 같은 바탕) 로 옮김.

## 평가 (eval)
- 주: VideoPhy (ICLR 2025; VideoCon-Physics, SA·PC = 점수 ≥ 0.5 비율), VideoPhy-2 (ICLR 2026; AutoRater 1–5, ≥4 비율)
  — 공식 code: `baselines/VideoREPA/evaluation/` (2026-11-27 전 `utils_local/third_party/`), 가중치 `ckpt/original_ckpt/evaluator/phyeval/`, wrapper `utils_local/physbench/videophy_eval.py`.
- 보조: PhyGenBench (ICML 2025). 개선 논문들이 실제로 보고하는 벤치마크는 VideoPhy·VideoPhy-2·PhyGenBench.
- 함께 남김: 정확 proxy 값, 움직임 양 (u_mag; 움직임이 줄어서 점수가 오르는지 가르기), pixel 차이.

## loop (앞으로)
1. 새 physical plausibility proxy 를 설계 (VJS 다음 후보는 Claude 가 스스로 제안).
2. 위 파이프라인 1–4 를 그 proxy 로 돌림 (online 작은 config → offline H100).
3. 결과를 보고 proxy 를 고치거나 바꿈.
- **종료 조건**: 현 SOTA (VideoREPA, PHANTOM 등) 의 eval (VideoPhy PC 등) 을 같은 조건에서 유의미하게 이김 → 실험을 논문으로 정리.

## 지킬 것
batch + resume, results/·eval/·record/ path 규칙 (판정 `<ID>/eval/<ID>.json`), 학습 가중치는 `ckpt/lora_ckpt/ours/<바탕>/<loss>/…` (baseline 재학습은 `ckpt/lora_ckpt/baselines/<방법>/…`), 평가기 가중치는 `ckpt/original_ckpt/evaluator/<bench>/`,
TODO 이름 "<ID>: <이름>", 다운로드·설치는 사용자 확인 뒤, 실행 중 shell 은 고치지 않음.

## 판정 2 단계 (사용자 지정, 2026-11-17)
1. online (4090, 작은 config): 우리 proxy LoRA − VideoREPA (같은 data·step·seed·평가 prompt 로 다시 학습) 의 VideoPhy PC 짝 차이 > 0 (부호 p<0.05), SA 유지, u_mag 보정 뒤에도.
**PHANTOM 비교는 보류 (사용자 지시, 2026-11-17 10:30 KST "일단 PHANTOM 은 비교하지 마")** — 지금은 1 단계 (VideoREPA·WMReward 같은 조건 비교) 만 판정에 씀. 아래 2 는 다시 지시가 있을 때만.
2. (보류) offline (H100, 공식 설정 480×832·VideoPhy 344 prompt): PHANTOM (CVPR 2026) 논문 수치 (Wan2.2-TI2V-5B SA 47.5 / PC 37.9) 를 넘는가. 같은 설정에서 base 41.5 / 25.2 가 재현되는지 먼저 확인. PHANTOM 은 학습 code 가 공개되지 않아 논문 수치로만 비교.

## 평가 = VideoREPA 평가 방법 그대로 (사용자 지시, 2026-11-17 11:53 KST "철저하게 videorepa eval 방법을 따라가자")
- prompt: VideoPhy 공식 344 (`baselines/VideoREPA/evaluation/videophy/videophy.txt`), prompt 당 1 영상, seed 42.
- 점수: 공식 eval_pipeline (VideoCon-Physics) → `calculate_mean.py` 그대로 = SA·PC 각각 점수 ≥ 0.5 비율 (%). VideoPhy-2 도 VIDEOPHY2/calculate_mean.py 그대로.
- 판정 표 주 열 = SA %, PC %. raw 평균·u_mag·LPMC/PGML translation·VJS 는 보조 (논문 평가 아님).
- 평가기 재현 확인: VideoREPA 공개 영상 (examples/assets/videorepa_reference) 을 같은 pipeline 으로 채점해 README 표 (CogVideoX-5B 70.0/32.3 등) 와 비교.

## 메인 바탕 모델 (사용자 결정, 2026-11-18 13:37 KST)
Wan2.2-TI2V-5B (`ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers`) 로 통일. Wan2.1-1.3B 통일안은 취소 (Diffusers 판 다운로드 안 함). ours·base·VideoREPA·PGML 은 5B 에서 같은 조건으로 학습·평가. PhysVid 공개 ckpt 는 Wan2.1-1.3B 전용이라 같은 바탕 비교 불가.
