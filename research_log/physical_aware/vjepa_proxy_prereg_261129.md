# V-JEPA proxy 보류 영상 사전 등록 (2026-11-29, dev round 3 이후·보류 영상을 보기 전)

dev = topk_vjs_and_wmreward_track_pc_db100 (OpenVid 100 · 생성형 seed 0 × prompt 100). dev 에서 proxy 26 개를 시도 (vjepa_proxy_beats_wmreward/n100/results/proxy_pc_table.md).
보류 = vjepa_proxy_holdout_db100 (OpenVid seed 1 새 100, dev 제외 · 생성형 seed 1000 × 같은 prompt 100). 보류 영상에서는 아래 2 개만 잰다.

| key | 정의 | dev OpenVid ρ | dev 생성형 ρ |
|---|---|---:|---:|
| surp_s4_24 | V-JEPA 2 ViT-L predictor surprise (1−cos, causal context 8 frame), 24 fps 로 다시 고른 열의 간격 4 (≈ 6 fps, 16 frame ≈ 2.7 초), window 최대, 부호 반대 | 0.342 | 0.221 |
| ens_vjs_s4 | rank(Full VJS) 와 rank(−max surprise, 원본 fps 간격 4) 의 평균 | 0.471 | 0.198 |

판정 (미리 정함, Codex holdout r2 반영):
- 우월 (WMReward 보다 PC 를 더 잘 따라감) = Δρ = ρ(proxy, PC) − ρ(WMReward, PC) 의 영상 짝 bootstrap (2000 번, seed 0) 양쪽 p (eval/proxy_pc.json 의 vs_wmreward.p_boot) 에
  Holm step-down (2 proxy × 2 DB = 4 검정, α 0.05) 을 적용해 통과하고 Δρ > 0. 
- 그보다 약하면 (Δρ > 0 이지만 Holm 통과 못 함) "관측 ρ 가 WMReward 보다 큼" 으로만 쓰고 우월이라 하지 않음.
- 순열 p < 0.05 (ρ ≠ 0) 는 proxy 자체가 PC 와 관련 있는지만 보여줌.
WMReward·PC·Full VJS 는 db100 과 같은 절차 (같은 4 초 clip, VideoPhy batch 1). IntPhys 2 는 쓰지 않음.

## 추가 등록 (2026-11-29 09:2xZ, round 4 이후 · 보류 영상 결과를 보기 전)
| voe_surprise | Garrido et al. 2025 VoE: 24 fps 열 간격 4, 예측 tubelet 별 surprise 의 최대 (window·tubelet), context 4·8·12 frame 의 rank 평균, 부호 반대 | 0.306 | 0.249 |
→ 보류 영상에서 재는 proxy 는 3 개 (surp_s4_24, ens_vjs_s4, voe_surprise), Holm 은 3 proxy × 2 DB = 6 검정. 보류 run 명령의 VP_PREREG=surp_s4_24,ens_vjs_s4,voe_surprise.
