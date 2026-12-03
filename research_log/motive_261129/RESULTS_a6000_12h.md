# MOTIVE vs VoE surprise curation — a6000_12h 결과 (2026-11-30 20:54 UTC 끝)

설정: Wan2.2-TI2V-5B, 352×640×81 @16fps, pool OpenVid 1000 → 10% = 100 clip, query 10×5 (keyword, 미검수), LoRA r16 lr1e-5 500 step (full FT 5000 step), eval VideoPhy 앞 50 prompt × seed 0, NFE 50. 표 원본: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_tables/vpfirst50_seed0_352x640x81_fps16_nfe50/base+full_ft+random+motion_magnitude+motive_wo_motion_mask+motive+voe_surprise_6a2221c924/`

## 주 표
| arm | VideoPhy SA↑ | VideoPhy PC↑ | VideoPhy-2 SA↑ | VideoPhy-2 PC↑ |
|---|---:|---:|---:|---:|
| base | 0.18 [0.08, 0.30] | 0.06 [0.00, 0.14] | 0.50 [0.36, 0.64] | 0.78 [0.66, 0.88] |
| full FT | 0.40 [0.26, 0.54] | 0.18 [0.08, 0.30] | 0.72 [0.60, 0.84] | 0.86 [0.76, 0.94] |
| random<sup>*</sup> | 0.40 [0.26, 0.54] | 0.26 [0.14, 0.38] | 0.74 [0.62, 0.86] | 0.94 [0.86, 1.00] |
| motion mag | 0.46 [0.32, 0.60] | 0.26 [0.14, 0.38] | 0.68 [0.54, 0.80] | 0.86 [0.76, 0.94] |
| MOTIVE w/o MM | 0.42 [0.28, 0.56] | 0.28 [0.16, 0.42] | 0.60 [0.46, 0.74] | 0.86 [0.76, 0.94] |
| MOTIVE | 0.38 [0.26, 0.52] | 0.22 [0.12, 0.34] | 0.72 [0.58, 0.84] | 0.82 [0.70, 0.92] |
| ours (VoE surprise)<sup>*</sup> | 0.46 [0.32, 0.60] | 0.24 [0.12, 0.36] | 0.70 [0.58, 0.82] | 0.86 [0.76, 0.94] |

값 0–1 [영상 단위 bootstrap 95% CI, 10000 회, seed 0]. VideoPhy SA·PC = 점수 ≥ 0.5 비율, VideoPhy-2 SA·PC = 점수 ≥ 4 비율 (같은 영상을 두 평가기로). 영상 수: vp 50, vp2 50. FT seed 수: base 1, full FT 1, random 1, motion mag 1, MOTIVE w/o MM 1, MOTIVE 1, ours (VoE surprise) 1.
FT seed 1 개 — seed 변동은 CI 에 반영 안 됨 (조건부 결과: 이 FT seed 의 모델에 대한 영상 bootstrap).
<sup>*</sup> = baseline 묶음과 ours 묶음 각각의 최고 행 (VideoPhy-2 PC≥4, 동률은 VideoPhy-2 SA≥4 → VideoPhy PC → SA).

## VoE vs MOTIVE
판정 (주 지표 VideoPhy-2 PC≥4, VoE − MOTIVE): **유의한 차이를 확인하지 못함 (CI 가 0 포함)**

짝 = 같은 video 이름 (prompt·gen seed), FT seed 평균 (VoE 1 개, MOTIVE 1 개) 뒤 영상 단위 bootstrap 10000 회 (seed 0) 95% CI, p = 부호 검정 (양쪽, 동점 제외).

| 지표 | VoE | MOTIVE | Δ [95% CI] | p | 판정 |
|---|---|---|---|---|---|
| VideoPhy-2 PC↑ | 0.86 | 0.82 | +0.040 [-0.060, +0.160] | 0.727 | 유의한 차이를 확인하지 못함 (CI 가 0 포함) |
| VideoPhy-2 SA↑ | 0.70 | 0.72 | -0.020 [-0.120, +0.080] | 1 | 유의한 차이를 확인하지 못함 (CI 가 0 포함) |
| VideoPhy SA↑ | 0.46 | 0.38 | +0.080 [-0.060, +0.220] | 0.388 | 유의한 차이를 확인하지 못함 (CI 가 0 포함) |
| VideoPhy PC↑ | 0.24 | 0.22 | +0.020 [-0.120, +0.160] | 1 | 유의한 차이를 확인하지 못함 (CI 가 0 포함) |
| Dynamic degree (보조: 움직임을 줄여 물리가 좋아 보이는지) | 0.70 | 0.66 | +0.040 [-0.060, +0.140] | 0.727 | 유의한 차이를 확인하지 못함 (CI 가 0 포함) |

## 결합 판정
# 판정 기준별 짝 비교 (판정 줄 있음)

결합 판정 (주 지표 VideoPhy-2 PC≥4): 선택 arm 이 base·random·motion mag **모두**보다 짝 CI 하한 > 0 → 예, 하나라도 상한 < 0 → 아니오, 그 밖 → 확인하지 못함. full FT 는 비교 줄만 (비열등성 검정은 하지 않음).

- **VoE**: 확인하지 못함 (CI 가 0 포함: base, random, motion mag)
- **MOTIVE**: 아니오 (random 보다 낮음)

## 선택 효과 (FT 없는 base 대비): VoE − base

## 보조
| arm | VideoPhy-2 SA 평균 (1–5) | VideoPhy-2 PC 평균 (1–5) | Dynamic degree |
|---|---:|---:|---:|
| base | 3.40 [3.12, 3.68] | 3.98 [3.80, 4.16] | 0.90 [0.80, 0.98] |
| full FT | 4.00 [3.76, 4.24]<br>Δ +0.60 [+0.38, +0.84] p=5.65e-06 | 4.16 [3.98, 4.34]<br>Δ +0.18 [-0.02, +0.38] p=0.169 | 0.70 [0.58, 0.82]<br>Δ -0.20 [-0.32, -0.08] p=0.00635 |
| random | 4.04 [3.78, 4.28]<br>Δ +0.64 [+0.44, +0.86] p=5.96e-08 | 4.18 [4.04, 4.32]<br>Δ +0.20 [+0.00, +0.40] p=0.0931 | 0.72 [0.58, 0.84]<br>Δ -0.18 [-0.30, -0.06] p=0.0117 |
| motion mag | 4.02 [3.78, 4.26]<br>Δ +0.62 [+0.44, +0.80] p=2.98e-08 | 4.10 [3.92, 4.28]<br>Δ +0.12 [-0.10, +0.34] p=0.442 | 0.82 [0.70, 0.92]<br>Δ -0.08 [-0.18, +0.00] p=0.219 |
| MOTIVE w/o MM | 3.94 [3.66, 4.22]<br>Δ +0.54 [+0.34, +0.78] p=1.94e-05 | 4.16 [3.98, 4.34]<br>Δ +0.18 [-0.02, +0.38] p=0.152 | 0.78 [0.66, 0.88]<br>Δ -0.12 [-0.22, -0.02] p=0.0703 |
| MOTIVE | 4.02 [3.76, 4.26]<br>Δ +0.62 [+0.44, +0.82] p=2.16e-07 | 4.06 [3.88, 4.24]<br>Δ +0.08 [-0.10, +0.26] p=0.629 | 0.66 [0.52, 0.78]<br>Δ -0.24 [-0.36, -0.12] p=0.00183 |
| ours (VoE surprise) | 3.98 [3.74, 4.22]<br>Δ +0.58 [+0.36, +0.82] p=2.74e-05 | 4.16 [3.98, 4.34]<br>Δ +0.18 [-0.02, +0.38] p=0.0931 | 0.70 [0.58, 0.82]<br>Δ -0.20 [-0.32, -0.10] p=0.00195 |

FT seed 1 개 — seed 변동은 CI 에 반영 안 됨 (조건부 결과: 이 FT seed 의 모델에 대한 영상 bootstrap).
보조 (주 표 밖). Δ = arm − base (같은 영상 짝, bootstrap 95% CI, 부호 검정 p). Dynamic degree = VBench 공식 (RAFT), PhyGenBench = 오픈 경로 (GPT-4o 없음; FT seed 평균, CI 없음).

## DB 비교
| DB | n | flow 크기 평균 (mag_mean) | OpenVid motion score | OpenVid aesthetic score |
|---|---:|---:|---:|---:|
| full_ft | 1000 | 1.644 [1.552, 1.739] | 6.427 [5.839, 7.051] | 5.916 [5.889, 5.943] |
| random | 100 | 1.650 [1.344, 2.028] | 7.589 [5.461, 10.092] | 5.872 [5.795, 5.952] |
| motion_magnitude | 100 | 5.169 [4.800, 5.581] | 9.426 [7.506, 11.635] | 5.808 [5.728, 5.890] |
| motive_wo_motion_mask | 100 | 1.725 [1.509, 1.950] | 5.716 [4.200, 7.645] | 5.929 [5.842, 6.019] |
| motive | 100 | 1.969 [1.734, 2.218] | 6.820 [5.115, 8.877] | 5.964 [5.878, 6.052] |
| voe_surprise | 100 | 1.196 [1.008, 1.399] | 8.798 [6.129, 11.865] | 5.962 [5.887, 6.040] |
| pool | 1000 | 1.644 [1.552, 1.739] | 6.427 [5.839, 7.051] | 5.916 [5.889, 5.943] |

평균 [clip 재표집 bootstrap 95% CI, 10000 회, seed 0]. pool = 선택 전 전체.

| 쌍 | Jaccard | 교집합 | n_a | n_b |
|---|---:|---:|---:|---:|
| full_ft vs random | 0.100 | 100 | 1000 | 100 |
| full_ft vs motion_magnitude | 0.100 | 100 | 1000 | 100 |
| full_ft vs motive_wo_motion_mask | 0.100 | 100 | 1000 | 100 |
| full_ft vs motive | 0.100 | 100 | 1000 | 100 |
| full_ft vs voe_surprise | 0.100 | 100 | 1000 | 100 |
| random vs motion_magnitude | 0.053 | 10 | 100 | 100 |
| random vs motive_wo_motion_mask | 0.053 | 10 | 100 | 100 |
| random vs motive | 0.064 | 12 | 100 | 100 |
| random vs voe_surprise | 0.075 | 14 | 100 | 100 |
| motion_magnitude vs motive_wo_motion_mask | 0.070 | 13 | 100 | 100 |
| motion_magnitude vs motive | 0.093 | 17 | 100 | 100 |
| motion_magnitude vs voe_surprise | 0.026 | 5 | 100 | 100 |
| motive_wo_motion_mask vs motive | 0.299 | 46 | 100 | 100 |
| motive_wo_motion_mask vs voe_surprise | 0.036 | 7 | 100 | 100 |
| motive vs voe_surprise | 0.081 | 15 | 100 | 100 |
