# GT (노션 [GT] 2. TODO List) 대 지금 code 점검 (2026-11-20, 읽기만)

결론: GT 4 항목 중 **맞는 것 1** (WMReward reward → full VJS), **고칠 것 1** (기존 metric 상관: WMReward 를 proxy 로 넣지 않음), **없는 것 1** (leading singular value 분석: code 없음), **GT 보다 앞서 만든 것 1** (GRPO triplet DB: GT 는 아직 정하지 않음 → 보류). 그리고 GT 밖 1 (저VRAM VJS 근사) 이 code 로 있음.

| GT 항목 | GT 가 말한 것 | 지금 code (shell · python) | 맞음 / 차이 | 할 일 (안) |
|---|---|---|---|---|
| [보조] 기존 metric 과의 상관 | 후보 proxy = full VJS **와 WMReward** | `_gen_rank_stage.sh` (b20_rank) 가 **VJS 로만** 순위·상위·하위를 정하고, `_rank_corr_stage.sh` (b21_corr) 는 WMReward 를 **평가기** (VJS 와 비교할 값) 로만 씀 | **차이**: WMReward 를 proxy 로 상위·하위를 골라 PC 와 비교하는 줄이 없음 | b21_corr 에 proxy 축 추가: proxy ∈ {full VJS, WMReward} 마다 상위·하위 선별 → PC 차·ρ. 표 행 = proxy |
| | seed 100 개 VD 생성 | offline: vp10 prompt × seed 100 (B20_N_SEEDS=100) ✓ / online: 2 prompt × seed 8 (작은 시험) | 맞음 (offline) | – |
| | 짝 DB (video, full VJS, WMReward, PC) | VJS = record/…/vjs/scores.jsonl, WMReward = record/…/wmreward/scores.jsonl, PC = eval/…/videophy_per_video.csv 가 따로; b21_videos.csv 에 영상별 한 줄로 합침 ✓ | 맞음 | 이름을 "짝 DB" 로 문서에 명시 |
| | 상위·하위 thre = 0.1 | offline B20_TOPK=10 of 100 = 0.1 ✓ / online 2 of 8 = 0.25 | 맞음 (offline); online 은 비율이 다름 | online 도 비율 (thre) 인자로: `TOPK = round(thre × n_seed)` |
| | proxy 마다 PC 와의 corr | VJS 대 PC: prompt 안 Spearman 평균·순열 p, 상위 − 하위 PC 차·순열 p ✓ | VJS 는 맞음, WMReward 는 없음 | 위와 같음 |
| [보조] VJS leading singular value 분석 | Datasets: OpenVid (실영상) + IntPhys 2 (sim), 각 10 개 | 없음. 가까운 것: `aprx_vjs_matches_full_vjs.sh` (B7) = IntPhys 2 만 (그룹별 20), `tuned_aprx_vjs_matches_full_vjs.sh` (B10), JEPA-OpenVid (VJS 만, 근사·PC 없음) | **없음** | 새 shell `exp_add/vjs_phy/leading_sgv_orders_like_pc.sh` |
| | 영상마다 full VJS · PC · singular value 전부 | full VJS 측정 code 는 singular value 를 `sv/` 에 저장함 (B1 measure) ✓, IntPhys 2·OpenVid 영상의 PC (VideoPhy) 는 잰 적 없음 | 부분 | IntPhys 2·OpenVid 영상에 VideoPhy PC (caption 필요) 붙이기 |
| | 근사 top-k VJS | b6_approx (rSVD top-k) · 정확 sv 의 top-k 합 (B10 의 "정확 top-k 기준선") ✓ | 맞음 (code 있음) | 정확 sv 의 top-k 합을 쓰면 새 GPU 계산 없이 가능 |
| | PC 순서 대 VJS·근사 순서의 차이 metric (탑티어 논문에서 찾기) | B7·B10 은 근사 대 **정확 VJS** 의 Spearman·Kendall·top/bottom-5, PC 와 비교는 없음 | **차이** | metric 후보: Kendall τ_b, Spearman ρ, NDCG@k (문헌 확인 필요) |
| | 결과: dataset 마다 표 (행 = full VJS·근사 top-k, 열 = PC 순서 metric) | 없음 | 없음 | – |
| [메인] WMReward reward → full VJS | WMReward (2601.10553) BoN 실행 + reward 를 full VJS 로 바꿔 실행 | `vjs/ours/vjs_bon_matches_wmreward_bon.sh` (b24_bon + wmreward_bon): 공식 BoN (argmin surprise) 대 argmax full VJS, 같은 후보 묶음, VideoPhy SA·PC ✓ | **맞음**. 다른 점 하나: 공식 scorer ViT-g 대신 ViT-L (가중치가 이미 있는 것; 문서에 적혀 있음) | ViT-g 로 맞출지 사용자 확인 |
| | Medium Task: fine-tuning 에 VJS grad 를 흘리는 근사 (JS 참고), backward 를 forward 처럼 근사하는 공부 | 관련 code 는 있음 (aprx_vjs loss = rSVD 근사 grad, vjs_draft = DRaFT 미분) 이지만 이 항목으로 만든 것은 아님 | 공부 단계 (code 없음이 맞음) | – |
| [아이디어] GRPO triplet DB | "마땅히 무엇을 할지 정해지지 않음, ARIS 로 R.H." | `vjs/ours/vjs_triplets_agree_pc.sh` (b28_triplets) 를 이미 만듦 | **GT 보다 앞섬** | 돌리지 않고 보류 (하네스 규칙 9) |
| (GT 밖) V-JEPA 경량화 | 회의 메모에만 ("main contribution") | `exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh` (b26_lowvram) | GT 에 없음 | 사용자 확인 전 보류 |

## 하네스가 GT 와 달랐던 점 (그래서 고친 것)
- 한 목표를 단계별 번호 (B20 생성·선별 / B21 상관 / B28 triplet) 로 쪼갬 → 규칙 9: 같은 목표는 한 항목·한 shell.
- GT 의 "후보" (proxy 여럿) 를 code 에서 하나 (VJS) 로 줄임 → 점검표 (이 문서) 를 code 생성 뒤 반드시 남김.
- 회의 메모 (Naive) 의 항목을 GT 확정 전에 code 로 만듦 (B26·B28) → GT 에 없거나 "정해지지 않음" 이면 code 를 만들지 않음.
