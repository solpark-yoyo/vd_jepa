# 261124 meeting · 2. TODO list — GT 꼴로 다시 (2026-11-20)

기준: 사용자 GT = 노션 "1. Naive TODO list" 의 `[GT] 2. TODO List` (2026-11-20 08:11 편집). 이 문서는 GT 항목을 하네스 규칙 (전역 CLAUDE.md 9) 꼴로 다시 쓰고, 각 항목에 지금 있는 shell 과 차이를 붙인 것. 번호 (B20 …) 는 맨 아래 대응표에만.

## [보조 실험] 기존 metric 과의 상관 확인
- 실험 목표: 후보 proxy 가 physical plausibility 를 대표하는지 안다.
- 후보: full VJS, WMReward reward (CVPR 26 highlight).
- 방법: prompt 마다 seed 100 개 VD 생성 —> 영상마다 full VJS · WMReward · VideoPhy PC 를 잰 짝 DB —> proxy 마다 상위 10 %·하위 10 % (thre = 0.1) 선별 —> proxy 마다 VideoPhy PC 와의 상관 (상위 − 하위 PC 차, prompt 안 Spearman).
- 결과: 표 (행 = proxy {full VJS, WMReward}, 열 = 상위 PC · 하위 PC · 차 · p · Spearman ρ · p).
- shell (지금): `exp_main/phy_aware/vjs/ours/_gen_rank_stage.sh` (생성·VJS·선별) + `_rank_corr_stage.sh` (상관). 다음 정리 때 한 shell `full_vjs_and_wmreward_track_pc.sh` 로 묶는 안.

## [보조 실험] VJS 의 leading singular value 분석
- 실험 목표: VJS 의 앞쪽 (leading) singular value 몇 개까지 물리 정보가 많은지 안다.
- Datasets: 실영상 OpenVid, unreal sim 영상 IntPhys 2.
- 방법: dataset 마다 영상 10 개 —> 영상마다 full VJS · PC (물리 기준 metric) · V-JEPA 2 의 singular value 전부 계산 —> top-k singular value 로 근사 VJS (k 여러 개) —> PC 로 줄 세운 순서와 full VJS · 근사 top-k VJS 로 줄 세운 순서의 차이를 순서 비교 metric (탑티어 논문에서 쓰는 것, 예 Kendall τ · Spearman ρ · NDCG) 으로 계산.
- 결과: dataset 마다 표 (행 = full VJS, 근사 top-k VJS (k 마다), 열 = PC 와의 순서 비교 metric).
- shell (지금): 없음 (가까운 것: `exp_add/vjs_phy/aprx_vjs_matches_full_vjs.sh` = IntPhys 2 만, 근사 대 정확, PC 없음). 만들 shell: `exp_add/vjs_phy/leading_sgv_orders_like_pc.sh`.

## [메인 실험] WMReward 의 reward 를 full VJS 로
- 실험 목표: WMReward (arXiv 2601.10553) 의 Best-of-N 에서 reward 만 full VJS 로 바꿔도 물리 타당성이 오르는지 본다 (실험 생성).
- 방법: WMReward 공식 BoN 그대로 —> reward = full VJS (argmax) 로 바꾼 arm —> 같은 후보 묶음에서 VideoPhy SA·PC 비교.
- 이어서 (Medium Task): fine-tuning 에 VJS 의 grad 를 흘리는 엔지니어링 근사 찾기 (참고 JS, arXiv 2605.24631); 교수님: backward path 를 forward path 처럼 근사하는 공부.
- 결과: 표 (행 = base · WMReward BoN · VJS BoN, 열 = PC · SA · base 대비 차).
- shell (지금): `exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon.sh` (+ baseline `vjs/baselines/wmreward.sh`). Medium Task 는 code 없음 (공부 단계).

## [아이디어 구상] GRPO 용 triplet DB
- GT: "마땅히 무엇을 할지 정해지지 않음, ARIS 기반 R.H. 돌려야 할 듯" → **code 를 만들지 않는 항목**.
- 지금: `vjs/ours/vjs_triplets_agree_pc.sh` 가 이미 있음 (GT 보다 앞서 만듦) → 돌리지 않고 보류.

## 보류 (회의 메모에만 있고 GT 에 없음)
- V-JEPA 경량화 (저VRAM VJS 근사, `exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh`): 메모에는 "main contribution" 이지만 GT 2. TODO list 에는 없음 → 사용자 확인 전까지 보류.
- rejection sampling (denoising 중간 batch 에서 VJS 로 거름): GT 에 없음.

## 대응표 (번호는 여기만)
| GT 항목 | 옛 번호 | shell |
|---|---|---|
| 기존 metric 과의 상관 | B20 + B21 | vjs/ours/_gen_rank_stage.sh, _rank_corr_stage.sh |
| leading singular value 분석 | (없음; 가까운 것 B7·B10·B26) | 새로 만들 것 |
| WMReward reward → full VJS | B24 (+ B13) | vjs/ours/vjs_bon_matches_wmreward_bon.sh |
| GRPO triplet DB | B28 | vjs/ours/vjs_triplets_agree_pc.sh (보류) |
| (GT 밖) 경량화 | B26 | exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh (보류) |
