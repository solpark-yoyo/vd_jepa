# LOOP_RESULTS — physical_aware (주제 B)

shells/others/exp_main/physical_aware/run_<TODO>.sh 가 끝날 때마다 `## <TODO> … — 예/아니오/실패/중단` 블록을 덧붙인다 (결론 먼저).

## B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T06:01:17Z — 예
- 결론: score 가 나온 video 타당 4 · 위반 4
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: {"scored_possible": 4, "scored_impossible": 4, "listed": 8, "measure_hours_total": 0.132}
- GPU-h: 0.13
- 결과: `workdir/exp_main/physical_aware/online/B1/B1.json` /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online/B1/B1_list_Debug.csv /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online/B1/B1_coverage_Debug_T=8_fps=4.csv /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online/B1/B1_scores/Debug_T=8_fps=4

## B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T06:12:57Z — 예
- 결론: score 가 나온 video 타당 5 · 위반 5
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: {"scored_possible": 5, "scored_impossible": 5, "listed": 10, "measure_hours_total": 0.157}
- GPU-h: 0.16
- 결과: `workdir/exp_main/physical_aware/online_n10/B1/B1.json` /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online_n10/B1/B1_list_Main.csv /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online_n10/B1/B1_coverage_Main_T=8_fps=4.csv /home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/exp_main/physical_aware/online_n10/B1/B1_scores/Main_T=8_fps=4

## [online] B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T08:34:20Z — 예
- 결론: score 가 나온 video 타당 2 · 위반 2 / 목록 4
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: {"scored_possible": 2, "scored_impossible": 2, "listed": 4, "measure_hours_total": 0.065}
- GPU-h: 0.08
- 결과: `workdir/online/physical_aware/B1/B1.json`

## [online] B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T08:36:47Z — 실패
- 결론: measure 실패 rc=143 (다시 실행하면 잰 video 는 건너뛰고 이어서)
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: null
- GPU-h: 0.04
- 결과: `workdir/online/physical_aware/B1/B1.json`

## [online] B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T08:39:12Z — 예
- 결론: score 가 나온 video 타당 4 · 위반 4 / 목록 8
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: {"scored_possible": 4, "scored_impossible": 4, "listed": 8, "measure_hours_total": 0.133}
- GPU-h: 0.03
- 결과: `workdir/online/physical_aware/B1/B1.json`

## [online] B2 JEPA Score 가 physical plausibility 와 대응하는가 — 2026-11-16T08:39:37Z — 아니오
- 결론: complete scene 2 중 타당 > 위반 2 (부호 검정 p=0.5), AUROC 0.562, 짝 순위 정확도 0.500 [0.500, 0.500], 방향 일치 (video 타당 4 · 위반 4, score 있는 video 8/8) | 보조: 짝 4 개 타당>위반 2 (평균 diff 50.08896827697754, 부호 p 1.0, Wilcoxon p 0.875)
- 판정 기준: 예 = 두 집합의 score 가 일관되게 다름 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치)
- 값: {
 "verdict": "아니오",
 "summary": "complete scene 2 중 타당 > 위반 2 (부호 검정 p=0.5), AUROC 0.562, 짝 순위 정확도 0.500 [0.500, 0.500], 방향 일치 (video 타당 4 · 위반 4, score 있는 video 8/8)",
 "n_scene_complete": 2,
 "n_scene_any": 2,
 "pos_scene": 2,
 "nonzero_scene": 2,
 "sign_p": 0.5,
 "auroc": 0.5625,
 "direction_sign_test": 1,
 "direction_auroc": 1,
 "directions_agree": true,
 "reward_sign": 0,
 "pair_acc": 0.5,
 "pair_acc_ci95": [
  0.5,
  0.5
 ],
 "n_pairs": 4,
 "n_pos": 4,
 "n_neg": 4,
 "n_scored": 8,
 "n_listed": 8,
 "thresholds": {
  "alpha": 0.05,
  "min_gap": 0.1
 },
 "aux": {
  "nuisance_paired": {
   "frame_diff": {
    "n_scene": 2,
    "pos_scene": 1,
    "nonzero": 2,
    "sign_p": 1.0,
    "pos_rate": 0.5,
    "pair_acc": 0.5,
    "pair_acc_ci95": [
     0.5,
     0.5
    ]
   },
   "png_bpp": {
    "n_scene": 2,
    "pos_scene": 2,
    "nonzero": 2,
    "sign_p": 0.5,
    "pos_rate": 1.0,
    "pair_acc": 0.75,
    "pair_acc_ci95": [
     0.5,
     1.0
    ]
   },
   "grad_mag": {
    "n_scene": 2,
    "pos_scene": 1,
    "nonzero": 2,
    "sign_p": 1.0,
    "pos_rate": 0.5,
    "pair_acc": 0.25,
    "pair_acc_ci95": [
     0.0,
     0.5
    ]
   },
   "luma": {
    "n_scene": 2,
    "pos_scene": 1,
    "nonzero": 2,
    "sign_p": 1.0,
    "pos_rate": 0.5,
    "pair_acc": 0.5,
    "pair_acc_ci95": [
     0.5,
     0.5
    ]
   }
  },
  "by_condition": {
   "solidity": {
    "n_scene": 2,
    "pos_scene": 2,
    "nonzero": 2,
    "sign_p": 0.5,
    "pos_rate": 1.0
   }
  },
  "coverage": {
   "pairs_in_window": 0,
   "pair_acc_in_window": null,
   "pair_acc_in_window_ci95": [
    null,
    null
   ]
  }
 }
}
- GPU-h: 0.00
- 결과: `workdir/online/physical_aware/B2/B2.json`

## [online] B1 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline — 2026-11-16T08:40:33Z — 예
- 결론: score 가 나온 video 타당 4 · 위반 4 / 목록 8
- 판정 기준: 두 집합 모두 video 별 score 가 나옴
- 값: {"scored_possible": 4, "scored_impossible": 4, "listed": 8, "measure_hours_total": 0.134}
- GPU-h: 0.01
- 결과: `workdir/online/physical_aware/B1/B1.json`

## [online] B3 JEPA quantity 를 LoRA reward 로 쓰기 (practical) — 2026-11-16T09:01:30Z — 중단
- 결론: LoRA 학습이 step 1 에서 멈춤 (STOP_AFTER; 같은 명령으로 이어서)
- 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
- 값: null
- GPU-h: 0.18
- 결과: `workdir/online/physical_aware/B3/B3.json`

## [online] B3 JEPA quantity 를 LoRA reward 로 쓰기 (practical) — 2026-11-16T09:08:02Z — 아니오
- 결론: score: video 4 중 오름 3 내림 1, 평균 delta 74.480, 부호 p 0.625 (B2 판정이 '예' 가 아니면 FORCE 시험)
- 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
- 값: {
 "score": {
  "n": 4,
  "n_up": 3,
  "n_down": 1,
  "mean_delta": 74.48015594482422,
  "median_delta": 78.76158142089844,
  "sign_p": 0.625,
  "wilcoxon_p": 0.25
 },
 "by_prompt": {
  "p00": {
   "n": 2,
   "n_up": 1,
   "n_down": 1,
   "mean_delta": 41.89027404785156,
   "median_delta": 41.89027404785156,
   "sign_p": 1.0,
   "wilcoxon_p": 1.0
  },
  "p01": {
   "n": 2,
   "n_up": 2,
   "n_down": 0,
   "mean_delta": 107.07003784179688,
   "median_delta": 107.07003784179688,
   "sign_p": 0.5,
   "wilcoxon_p": 0.5
  }
 }
}
- GPU-h: 0.11
- 결과: `workdir/online/physical_aware/B3/B3.json`

## [online] B4 contrastive (physical +, 위반 −) reward — 2026-11-16T09:24:39Z — 아니오
- 결론: contrastive_reward: video 4 중 오름 1 내림 3, 평균 delta -15.471, 부호 p 0.625 (B2 판정이 '예' 가 아니면 FORCE 시험)
- 판정 기준: 예 = LoRA 뒤 contrastive reward 가 오름 (평균 delta > 0, 부호 검정 p<0.05); B3 와 개선 폭 비교는 before_after.json
- 값: {
 "score": {
  "n": 4,
  "n_up": 4,
  "n_down": 0,
  "mean_delta": 245.29060745239258,
  "median_delta": 236.58653259277344,
  "sign_p": 0.125,
  "wilcoxon_p": 0.125
 },
 "by_prompt": {
  "p00": {
   "n": 2,
   "n_up": 2,
   "n_down": 0,
   "mean_delta": 62.20683288574219,
   "median_delta": 62.20683288574219,
   "sign_p": 0.5,
   "wilcoxon_p": 0.5
  },
  "p01": {
   "n": 2,
   "n_up": 2,
   "n_down": 0,
   "mean_delta": 428.37438201904297,
   "median_delta": 428.37438201904297,
   "sign_p": 0.5,
   "wilcoxon_p": 0.5
  }
 },
 "contrastive_reward": {
  "n": 4,
  "n_up": 1,
  "n_down": 3,
  "mean_delta": -15.470867156982422,
  "median_delta": -36.368019104003906,
  "sign_p": 0.625,
  "wilcoxon_p": 0.875
 }
}
- GPU-h: 0.28
- 결과: `workdir/online/physical_aware/B4/B4.json`

## [online] B6 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T10:29:07Z — 중단
- 결론: b6_approx 가 신호로 멈춤 rc=143 (같은 명령으로 이어서)
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: null
- GPU-h: 0.37
- 결과: `workdir/online/physical_aware/B6/B6.json`

## [online] B5 VJS-LoRA 가 생성 video 를 바꾸는가 (PGML 식 지표) — 2026-11-16T10:32:22Z — 실패
- 결론: 평가 생성 (base) 실패
- 판정 기준: 예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (보정 없음)
- 값: null
- GPU-h: 0.43
- 결과: `workdir/online/physical_aware/B5/B5.json`

## [online] B6 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T10:38:31Z — 아니오
- 결론: exact: rho 1, 짝 6/9 타당>위반 (p 0.51), AUROC 0.54, 56.5 s, 9 GB; approx_k3: rho 0.74, 짝 5/9 타당>위반 (p 1), AUROC 0.63, 0.853 s, 6.4 GB; approx_k8: rho 0.79, 짝 6/9 타당>위반 (p 0.51), AUROC 0.59, 1.53 s, 6.5 GB; approx_k16: rho 0.83, 짝 5/9 타당>위반 (p 1), AUROC 0.6, 2.68 s, 6.6 GB
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: {"exact": {"spearman_vs_exact": 0.9999999999999999, "spearman_vs_exact_topk": null, "n_pairs": 9, "pairs_possible_gt_impossible": 6, "mean_diff": 33.8175540500217, "sign_p": 0.5078125, "auroc_all_videos": 0.5432098765432098, "b2_auroc_complete": 0.5625, "b2_verdict": "아니오", "time_s_per_video": 56.47388888888889, "peak_vram_mib": 9223.0}, "approx_k3": {"spearman_vs_exact": 0.7399380804953559, "spearman_vs_exact_topk": 0.5995872033023735, "n_pairs": 9, "pairs_possible_gt_impossible": 5, "mean_diff": 0.6382807625664605, "sign_p": 1.0, "auroc_all_videos": 0.6296296296296297, "b2_auroc_complete": 0.875, "b2_verdict": "아니오", "time_s_per_video": 0.8532222222222222, "peak_vram_mib": 6567.0}, "approx_k8": {"spearman_vs_exact": 0.7936016511867904, "spearman_vs_exact_topk": 0.8080495356037151, "n_pairs": 9, "pairs_possible_gt_impossible": 6, "mean_diff": 1.1514856550428603, "sign_p": 0.5078125, "auroc_all_videos": 0.5925925925925926, "b2_auroc_complete": 0.75, "b2_verdict": "아니오", "time_s_per_video": 1.5271666666666668, "peak_vram_mib": 6627.0}, "approx_k16": {"spearman_vs_exact": 0.8307533539731681, "spearman_vs_exact_topk": 0.8637770897832816, "n_pairs": 9, "pairs_possible_gt_impossible": 5, "mean_diff": 1.8656989203559027, "sign_p": 1.0, "auroc_all_videos": 0.6049382716049383, "b2_auroc_complete": 0.625, "b2_verdict": "아니오", "time_s_per_video": 2.675333333333333, "peak_vram_mib": 6723.0}}
- GPU-h: 0.15
- 결과: `workdir/online/physical_aware/B6/B6.json`

## [online] B6 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T11:01:49Z — 아니오
- 결론: exact: rho 1, 짝 6/9 타당>위반 (p 0.51), AUROC 0.54, 58.7 s, 9 GB; approx_k3: rho 0.74, 짝 5/9 타당>위반 (p 1), AUROC 0.63, 0.853 s, 6.4 GB; approx_k8: rho 0.79, 짝 6/9 타당>위반 (p 0.51), AUROC 0.59, 1.53 s, 6.5 GB; approx_k16: rho 0.83, 짝 5/9 타당>위반 (p 1), AUROC 0.6, 2.68 s, 6.6 GB
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: {"exact": {"spearman_vs_exact": 0.9999999999999999, "spearman_vs_exact_topk": null, "n_pairs": 9, "pairs_possible_gt_impossible": 6, "mean_diff": 33.8175540500217, "sign_p": 0.5078125, "auroc_all_videos": 0.5432098765432098, "b2_auroc_complete": 0.5625, "b2_verdict": "아니오", "time_s_per_video": 58.656, "peak_vram_mib": 9223.0}, "approx_k3": {"spearman_vs_exact": 0.7399380804953559, "spearman_vs_exact_topk": 0.5995872033023735, "n_pairs": 9, "pairs_possible_gt_impossible": 5, "mean_diff": 0.6382807625664605, "sign_p": 1.0, "auroc_all_videos": 0.6296296296296297, "b2_auroc_complete": 0.875, "b2_verdict": "아니오", "time_s_per_video": 0.8532222222222222, "peak_vram_mib": 6567.0}, "approx_k8": {"spearman_vs_exact": 0.7936016511867904, "spearman_vs_exact_topk": 0.8080495356037151, "n_pairs": 9, "pairs_possible_gt_impossible": 6, "mean_diff": 1.1514856550428603, "sign_p": 0.5078125, "auroc_all_videos": 0.5925925925925926, "b2_auroc_complete": 0.75, "b2_verdict": "아니오", "time_s_per_video": 1.5271666666666668, "peak_vram_mib": 6627.0}, "approx_k16": {"spearman_vs_exact": 0.8307533539731681, "spearman_vs_exact_topk": 0.8637770897832816, "n_pairs": 9, "pairs_possible_gt_impossible": 5, "mean_diff": 1.8656989203559027, "sign_p": 1.0, "auroc_all_videos": 0.6049382716049383, "b2_auroc_complete": 0.625, "b2_verdict": "아니오", "time_s_per_video": 2.675333333333333, "peak_vram_mib": 6723.0}}
- GPU-h: 0.36
- 결과: `workdir/online/physical_aware/B6/B6.json`

## [online] B3b JEPA-SCORE 를 LoRA 에 직접 역전파 (DRaFT K=1, js_gd 근사 gradient) — 2026-11-16T11:15:51Z — 중단
- 결론: DRaFT 학습이 step 1 에서 멈춤 (DRAFT_STOP_AFTER; 같은 명령으로 이어서)
- 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
- 값: null
- GPU-h: 0.49
- 결과: `workdir/online/physical_aware/B3b/B3b.json`

## [online] B6_main 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T11:16:18Z — 중단
- 결론: b6_approx 가 신호로 멈춤 rc=143 (같은 명령으로 이어서)
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: null
- GPU-h: 0.17
- 결과: `workdir/online/physical_aware/B6_main/B6_main.json`

## [online] B5 VJS-LoRA 가 생성 video 를 바꾸는가 (PGML 식 지표) — 2026-11-16T11:16:26Z — 예
- 결론: 짝 10: JEPA-SCORE +146 (8↑2↓ p=0.109); LPMC translation -0.00612 (2↑8↓ p=0.109); PGML translation -0.00726 (1↑9↓ p=0.0215); Motion magnitude -0.648 (1↑9↓ p=0.0215); Valid fraction +0.0166 (7↑3↓ p=0.344); CLIP Temporal +0.00414 (10↑0↓ p=0.00195); CLIP text score +0.00396 (5↑5↓ p=1); pix_l1 평균 0.2193; 부호 p<0.05: PGML translation, Motion magnitude, CLIP Temporal
- 판정 기준: 예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (보정 없음)
- 값: {
 "n_pairs": 10,
 "metrics": {
  "jepa_score": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": -396.7059722900391,
   "mean_lora": -251.15743103027344,
   "mean_diff": 145.5485412597656,
   "median_diff": 231.35884857177734,
   "sd_diff": 303.7176768950608,
   "n_up": 8,
   "n_down": 2,
   "n_better": 8,
   "sign_p": 0.109375,
   "wilcoxon_p": 0.10546875,
   "diffs": [
    -101.38330078125,
    274.0972900390625,
    231.6384735107422,
    105.138427734375,
    594.7355728149414,
    344.43848419189453,
    -540.4017333984375,
    231.0792236328125,
    48.134796142578125,
    268.0081787109375
   ],
   "name": "JEPA-SCORE"
  },
  "lpmc_trans": {
   "direction": -1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.02236408619210124,
   "mean_lora": 0.0162422742228955,
   "mean_diff": -0.006121811969205737,
   "median_diff": -0.0053407736122608185,
   "sd_diff": 0.009637211925741627,
   "n_up": 2,
   "n_down": 8,
   "n_better": 8,
   "sign_p": 0.109375,
   "wilcoxon_p": 0.064453125,
   "diffs": [
    0.0015813903883099556,
    -0.00044159963726997375,
    -0.02555087534710765,
    -0.014294324442744255,
    0.00973899569362402,
    -0.008129965513944626,
    -0.0026409849524497986,
    -0.007484128698706627,
    -0.010799208655953407,
    -0.00319741852581501
   ],
   "name": "LPMC translation"
  },
  "pgml_trans": {
   "direction": -1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.06601989679038525,
   "mean_lora": 0.058761796727776525,
   "mean_diff": -0.0072581000626087185,
   "median_diff": -0.00491691380739212,
   "sd_diff": 0.0093198673941441,
   "n_up": 1,
   "n_down": 9,
   "n_better": 9,
   "sign_p": 0.021484375,
   "wilcoxon_p": 0.02734375,
   "diffs": [
    -0.0013633966445922852,
    -0.013409465551376343,
    -0.003499828279018402,
    -0.02820773795247078,
    -0.003232821822166443,
    -0.0068199969828128815,
    0.0067147910594940186,
    -0.004084475338459015,
    -0.012928716838359833,
    -0.005749352276325226
   ],
   "name": "PGML translation"
  },
  "u_mag": {
   "direction": 0,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 1.8078517317771912,
   "mean_lora": 1.1596857905387878,
   "mean_diff": -0.6481659412384033,
   "median_diff": -0.5490825176239014,
   "sd_diff": 0.574362439857137,
   "n_up": 1,
   "n_down": 9,
   "n_better": null,
   "sign_p": 0.021484375,
   "wilcoxon_p": 0.00390625,
   "diffs": [
    -0.24653196334838867,
    -0.275962233543396,
    -1.867169737815857,
    -0.9996299743652344,
    0.12027299404144287,
    -0.5265903472900391,
    -0.7272309064865112,
    -0.5715746879577637,
    -1.1616802215576172,
    -0.22556233406066895
   ],
   "name": "Motion magnitude"
  },
  "valid_frac": {
   "direction": 0,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.7409931600093842,
   "mean_lora": 0.7576184630393982,
   "mean_diff": 0.016625303030014037,
   "median_diff": 0.020936816930770874,
   "sd_diff": 0.10996470583585102,
   "n_up": 7,
   "n_down": 3,
   "n_better": null,
   "sign_p": 0.34375,
   "wilcoxon_p": 0.322265625,
   "diffs": [
    0.11561393737792969,
    0.026096880435943604,
    -0.07522803544998169,
    0.01435631513595581,
    -0.22392958402633667,
    -0.005768954753875732,
    0.07547760009765625,
    0.03946733474731445,
    0.18439078330993652,
    0.015776753425598145
   ],
   "name": "Valid fraction"
  },
  "clip_temp": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.9884893953800201,
   "mean_lora": 0.9926305472850799,
   "mean_diff": 0.0041411519050598145,
   "median_diff": 0.004080146551132202,
   "sd_diff": 0.002659031806750494,
   "n_up": 10,
   "n_down": 0,
   "n_better": 10,
   "sign_p": 0.001953125,
   "wilcoxon_p": 0.001953125,
   "diffs": [
    0.00418853759765625,
    0.0015394091606140137,
    0.003993213176727295,
    0.006833255290985107,
    0.0019140243530273438,
    0.002563655376434326,
    0.004167079925537109,
    0.010147631168365479,
    0.001689314842224121,
    0.0043753981590271
   ],
   "name": "CLIP Temporal"
  },
  "clip_text": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.1533106528222561,
   "mean_lora": 0.15727303996682168,
   "mean_diff": 0.003962387144565582,
   "median_diff": 0.0006448328495025635,
   "sd_diff": 0.019082156858702858,
   "n_up": 5,
   "n_down": 5,
   "n_better": 5,
   "sign_p": 1.0,
   "wilcoxon_p": 0.625,
   "diffs": [
    -0.0027773529291152954,
    0.004067018628120422,
    -0.01653684675693512,
    -0.018392741680145264,
    -0.014019116759300232,
    0.017197847366333008,
    0.02717740833759308,
    -0.0076252371072769165,
    0.03604385256767273,
    0.014489039778709412
   ],
   "name": "CLIP text score"
  }
 },
 "pix_l1": {
  "n": 10,
  "mean": 0.21933144927024842,
  "min": 0.09464655816555023,
  "max": 0.32908710837364197
 },
 "sign_p_lt_0.05": [
  "PGML translation",
  "Motion magnitude",
  "CLIP Temporal"
 ],
 "jepa_sign": 1.0,
 "min_valid": 0.05,
 "note": "VJS-LoRA − base, 같은 prompt·seed 짝. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음."
}
- GPU-h: 0.73
- 결과: `workdir/online/physical_aware/B5/B5.json`

## [online] B6_main 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T11:46:42Z — 중단
- 결론: 신호를 받아 멈춤 (잰 video 는 남음, 같은 명령으로 이어서)
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: null
- GPU-h: 0.50
- 결과: `workdir/online/physical_aware/B6_main/B6_main.json`

## [online] B3b JEPA-SCORE 를 LoRA 에 직접 역전파 (DRaFT K=1, js_gd 근사 gradient) — 2026-11-16T11:50:42Z — 아니오
- 결론: score: video 4 중 오름 1 내림 3, 평균 delta -68.320, 부호 p 0.625 (B2 판정이 '예' 가 아니면 FORCE 시험)
- 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
- 값: {
 "score": {
  "n": 4,
  "n_up": 1,
  "n_down": 3,
  "mean_delta": -68.3199234008789,
  "median_delta": -41.474395751953125,
  "sign_p": 0.625,
  "wilcoxon_p": 0.25
 },
 "by_prompt": {
  "p00": {
   "n": 2,
   "n_up": 0,
   "n_down": 2,
   "mean_delta": -126.21141052246094,
   "median_delta": -126.21141052246094,
   "sign_p": 0.5,
   "wilcoxon_p": 0.5
  },
  "p01": {
   "n": 2,
   "n_up": 1,
   "n_down": 1,
   "mean_delta": -10.428436279296875,
   "median_delta": -10.428436279296875,
   "sign_p": 1.0,
   "wilcoxon_p": 1.0
  }
 }
}
- GPU-h: 0.58
- 결과: `workdir/online/physical_aware/B3b/B3b.json`

## [online] B5 VJS-LoRA 가 생성 video 를 바꾸는가 (PGML 식 지표) — 2026-11-16T11:54:37Z — 중단
- 결론: DRaFT 학습이 step 3 에서 멈춤 (B5_DRAFT_STOP_AFTER; 같은 명령으로 이어서)
- 판정 기준: 예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (보정 없음)
- 값: null
- GPU-h: 0.58
- 결과: `workdir/online/physical_aware/B5/B5.json`

## [online] B6_main 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T12:12:31Z — 아니오
- 결론: k=3: 높은 쪽 Possible, 짝 267/506 타당>위반 (평균 diff 0.0909, 부호 p 0.23), scene 134/253 (p 0.379), AUROC 0.52, 0.817 s/video, 6.41 GB; k=8: 높은 쪽 Possible, 짝 262/506 타당>위반 (평균 diff 0.136, 부호 p 0.45), scene 134/253 (p 0.379), AUROC 0.514, 1.53 s/video, 6.47 GB
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: {"k3": {"n_scored": 1012, "n_pairs": 506, "pairs_possible_gt_impossible": 267, "mean_diff": 0.0908635897127536, "pair_sign_p": 0.22999057909717818, "n_scene_complete": 253, "scene_possible_gt": 134, "scene_sign_p": 0.3788021346118747, "auroc_all_videos": 0.5196691090315424, "direction": "Possible", "time_s_per_video": 0.817343224530168, "peak_vram_mib": 6567.0, "b2_verdict": "아니오"}, "k8": {"n_scored": 1012, "n_pairs": 506, "pairs_possible_gt_impossible": 262, "mean_diff": 0.1358536618500359, "pair_sign_p": 0.44983601040043647, "n_scene_complete": 253, "scene_possible_gt": 134, "scene_sign_p": 0.3788021346118747, "auroc_all_videos": 0.5136308956552985, "direction": "Possible", "time_s_per_video": 1.5314466403162057, "peak_vram_mib": 6627.0, "b2_verdict": "아니오"}}
- GPU-h: 0.43
- 결과: `workdir/online/physical_aware/B6_main/B6_main.json`

## [online] B5 VJS-LoRA 가 생성 video 를 바꾸는가 (PGML 식 지표) — 2026-11-16T12:41:12Z — 예
- 결론: 짝 10: JEPA-SCORE +146 (8↑2↓ p=0.109); LPMC translation -0.00612 (2↑8↓ p=0.109); PGML translation -0.00726 (1↑9↓ p=0.0215); Motion magnitude -0.648 (1↑9↓ p=0.0215); Valid fraction +0.0166 (7↑3↓ p=0.344); CLIP Temporal +0.00414 (10↑0↓ p=0.00195); CLIP text score +0.00396 (5↑5↓ p=1); pix_l1 평균 0.2193; 부호 p<0.05: PGML translation, Motion magnitude, CLIP Temporal | vjs_draft 부호 p<0.05: Valid fraction / u_mag 보정 p<0.05: Valid fraction
- 판정 기준: 예 = 지표 하나 이상에서 짝 차이 (VJS-LoRA − base) 의 부호 검정 p<0.05 (보정 없음)
- 값: {
 "n_pairs": 10,
 "metrics": {
  "jepa_score": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": -396.7059722900391,
   "mean_lora": -251.15743103027344,
   "mean_diff": 145.5485412597656,
   "median_diff": 231.35884857177734,
   "sd_diff": 303.7176768950608,
   "n_up": 8,
   "n_down": 2,
   "n_better": 8,
   "sign_p": 0.109375,
   "wilcoxon_p": 0.10546875,
   "diffs": [
    -101.38330078125,
    274.0972900390625,
    231.6384735107422,
    105.138427734375,
    594.7355728149414,
    344.43848419189453,
    -540.4017333984375,
    231.0792236328125,
    48.134796142578125,
    268.0081787109375
   ],
   "name": "JEPA-SCORE"
  },
  "lpmc_trans": {
   "direction": -1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.02236408619210124,
   "mean_lora": 0.0162422742228955,
   "mean_diff": -0.006121811969205737,
   "median_diff": -0.0053407736122608185,
   "sd_diff": 0.009637211925741627,
   "n_up": 2,
   "n_down": 8,
   "n_better": 8,
   "sign_p": 0.109375,
   "wilcoxon_p": 0.064453125,
   "diffs": [
    0.0015813903883099556,
    -0.00044159963726997375,
    -0.02555087534710765,
    -0.014294324442744255,
    0.00973899569362402,
    -0.008129965513944626,
    -0.0026409849524497986,
    -0.007484128698706627,
    -0.010799208655953407,
    -0.00319741852581501
   ],
   "name": "LPMC translation"
  },
  "pgml_trans": {
   "direction": -1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.06601989679038525,
   "mean_lora": 0.058761796727776525,
   "mean_diff": -0.0072581000626087185,
   "median_diff": -0.00491691380739212,
   "sd_diff": 0.0093198673941441,
   "n_up": 1,
   "n_down": 9,
   "n_better": 9,
   "sign_p": 0.021484375,
   "wilcoxon_p": 0.02734375,
   "diffs": [
    -0.0013633966445922852,
    -0.013409465551376343,
    -0.003499828279018402,
    -0.02820773795247078,
    -0.003232821822166443,
    -0.0068199969828128815,
    0.0067147910594940186,
    -0.004084475338459015,
    -0.012928716838359833,
    -0.005749352276325226
   ],
   "name": "PGML translation"
  },
  "u_mag": {
   "direction": 0,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 1.8078517317771912,
   "mean_lora": 1.1596857905387878,
   "mean_diff": -0.6481659412384033,
   "median_diff": -0.5490825176239014,
   "sd_diff": 0.574362439857137,
   "n_up": 1,
   "n_down": 9,
   "n_better": null,
   "sign_p": 0.021484375,
   "wilcoxon_p": 0.00390625,
   "diffs": [
    -0.24653196334838867,
    -0.275962233543396,
    -1.867169737815857,
    -0.9996299743652344,
    0.12027299404144287,
    -0.5265903472900391,
    -0.7272309064865112,
    -0.5715746879577637,
    -1.1616802215576172,
    -0.22556233406066895
   ],
   "name": "Motion magnitude"
  },
  "valid_frac": {
   "direction": 0,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.7409931600093842,
   "mean_lora": 0.7576184630393982,
   "mean_diff": 0.016625303030014037,
   "median_diff": 0.020936816930770874,
   "sd_diff": 0.10996470583585102,
   "n_up": 7,
   "n_down": 3,
   "n_better": null,
   "sign_p": 0.34375,
   "wilcoxon_p": 0.322265625,
   "diffs": [
    0.11561393737792969,
    0.026096880435943604,
    -0.07522803544998169,
    0.01435631513595581,
    -0.22392958402633667,
    -0.005768954753875732,
    0.07547760009765625,
    0.03946733474731445,
    0.18439078330993652,
    0.015776753425598145
   ],
   "name": "Valid fraction"
  },
  "clip_temp": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.9884893953800201,
   "mean_lora": 0.9926305472850799,
   "mean_diff": 0.0041411519050598145,
   "median_diff": 0.004080146551132202,
   "sd_diff": 0.002659031806750494,
   "n_up": 10,
   "n_down": 0,
   "n_better": 10,
   "sign_p": 0.001953125,
   "wilcoxon_p": 0.001953125,
   "diffs": [
    0.00418853759765625,
    0.0015394091606140137,
    0.003993213176727295,
    0.006833255290985107,
    0.0019140243530273438,
    0.002563655376434326,
    0.004167079925537109,
    0.010147631168365479,
    0.001689314842224121,
    0.0043753981590271
   ],
   "name": "CLIP Temporal"
  },
  "clip_text": {
   "direction": 1,
   "n": 10,
   "n_dropped_invalid": 0,
   "mean_base": 0.1533106528222561,
   "mean_lora": 0.15727303996682168,
   "mean_diff": 0.003962387144565582,
   "median_diff": 0.0006448328495025635,
   "sd_diff": 0.019082156858702858,
   "n_up": 5,
   "n_down": 5,
   "n_better": 5,
   "sign_p": 1.0,
   "wilcoxon_p": 0.625,
   "diffs": [
    -0.0027773529291152954,
    0.004067018628120422,
    -0.01653684675693512,
    -0.018392741680145264,
    -0.014019116759300232,
    0.017197847366333008,
    0.02717740833759308,
    -0.0076252371072769165,
    0.03604385256767273,
    0.014489039778709412
   ],
   "name": "CLIP text score"
  }
 },
 "pix_l1": {
  "n": 10,
  "mean": 0.21933144927024842,
  "min": 0.09464655816555023,
  "max": 0.32908710837364197
 },
 "sign_p_lt_0.05": [
  "PGML translation",
  "Motion magnitude",
  "CLIP Temporal"
 ],
 "jepa_sign": 1.0,
 "min_valid": 0.05,
 "note": "VJS-LoRA − base, 같은 prompt·seed 짝. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음."
}
- GPU-h: 0.77
- 결과: `workdir/online/physical_aware/B5/B5.json`

## [online] B3c: VJS 보조 loss LoRA (base + λ·VJS) — VJS 를 보조 loss 로 한 LoRA (L_base + λ·VJS, x̂0 에 VJS) — 2026-11-16T13:27:37Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = LoRA 뒤 같은 prompt·seed video 의 정확 JEPA-SCORE 가 오름 (평균 delta > 0, 부호 검정 p<0.05)
- 값: null
- GPU-h: 0.07
- 결과: `workdir/online/physical_aware/B3c/B3c.json`

## [online] B7: 근사 VJS 타당성 (그룹별 20) — 근사 VJS 가 정확 VJS 의 경향 (타당·위반) 과 그룹 안 순서를 재현하는가 (그룹별 같은 video) — 2026-11-16T14:03:29Z — 중단
- 결론: b6_approx 가 신호로 멈춤 rc=143 (같은 명령으로 이어서)
- 판정 기준: k 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 검정 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음; verdict = 어떤 k 가 예
- 값: null
- GPU-h: 0.53
- 결과: `workdir/online/physical_aware/B7/B7.json`

## [online] B7: 근사 VJS 타당성 (그룹별 20) — 근사 VJS 가 정확 VJS 의 경향 (타당·위반) 과 그룹 안 순서를 재현하는가 (그룹별 같은 video) — 2026-11-16T14:35:42Z — 아니오
- 결론: full: 높은 쪽 Possible (평균 P 254 / I 228), 짝 15/20 (p 0.0414), scene 8/10 (p 0.109), AUROC 0.52, 58.7 s/video; approx_k3: 높은 쪽 Possible (평균 P 13.7 / I 13.6), 짝 9/20 (p 0.824), scene 6/10 (p 0.754), AUROC 0.532, 짝 방향 일치 0.7 (κ 0.429), rho P 0.782 I 0.785 전체 0.777, 판정 아니오, 0.981 s/video; approx_k8: 높은 쪽 Possible (평균 P 33.4 / I 33), 짝 11/20 (p 0.824), scene 7/10 (p 0.344), AUROC 0.532, 짝 방향 일치 0.7 (κ 0.368), rho P 0.905 I 0.925 전체 0.917, 판정 아니오, 1.68 s/video; approx_k16: 높은 쪽 Possible (평균 P 61.9 / I 61), 짝 12/20 (p 0.503), scene 7/10 (p 0.344), AUROC 0.545, 짝 방향 일치 0.65 (κ 0.222), rho P 0.919 I 0.938 전체 0.934, 판정 아니오, 2.83 s/video
- 판정 기준: k 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 검정 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음; verdict = 어떤 k 가 예
- 값: {"k3": {"a_spearman_possible": 0.7819548872180451, "a_pass": false, "b_pair_agreement": 0.7, "b_pass": false, "c_trend": [false, "Possible"], "c_full_trend": [true, "Possible"], "c_pass": false, "verdict": "아니오"}, "k8": {"a_spearman_possible": 0.9052631578947369, "a_pass": true, "b_pair_agreement": 0.7, "b_pass": false, "c_trend": [false, "Possible"], "c_full_trend": [true, "Possible"], "c_pass": false, "verdict": "아니오"}, "k16": {"a_spearman_possible": 0.9187969924812031, "a_pass": true, "b_pair_agreement": 0.65, "b_pass": false, "c_trend": [false, "Possible"], "c_full_trend": [true, "Possible"], "c_pass": false, "verdict": "아니오"}}
- GPU-h: 0.53
- 결과: `workdir/online/physical_aware/B7/B7.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-16T15:50:24Z — 판단 불가
- 결론: aprx_vjs_loss − base (짝 2): PC -0.0103 (p 1, u_mag 보정 -0.0469 p 1), SA 0.000623 (p 0.5) | baseline: SA 0 PC 0 VP2 PC 5 VJS 18 u_mag 2.19; base: SA 0 PC 0 VP2 PC 4.5 VJS 347 u_mag 1.85; videorepa: SA 0 PC 0 VP2 PC 4.5 VJS 243 u_mag 2.1; aprx_vjs_loss: SA 0 PC 0 VP2 PC 5 VJS 384 u_mag 1.84
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 짝 차이 > 0 (부호 p<0.05), SA 평균 차이 ≥ 0, u_mag 보정 효과 > 0 (짝 < 6 이면 판단 불가)
- 값: {
 "arms": {
  "baseline": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 18.001686096191406,
   "u_mag_mean": 2.191121220588684,
   "lpmc_trans_mean": 0.019087684340775013,
   "clip_text_mean": 0.15920966863632202
  },
  "base": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 4.5,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 346.55049896240234,
   "u_mag_mean": 1.8489181995391846,
   "lpmc_trans_mean": 0.014068117830902338,
   "clip_text_mean": 0.179262176156044
  },
  "videorepa": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 2.5,
   "videophy2_PC_mean": 4.5,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 243.04861450195312,
   "u_mag_mean": 2.101850390434265,
   "lpmc_trans_mean": 0.015253940597176552,
   "clip_text_mean": 0.16979626566171646
  },
  "aprx_vjs_loss": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 384.08040618896484,
   "u_mag_mean": 1.8369418382644653,
   "lpmc_trans_mean": 0.013498123735189438,
   "clip_text_mean": 0.17301753163337708
  }
 },
 "refs": [
  "base",
  "baseline"
 ],
 "comparisons": [
  {
   "arm": "videorepa",
   "ref": "base",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 9.465217590332031e-05,
     "mean_lora": 0.00021696090698242188,
     "mean_diff": 0.00012230873107910156,
     "median_diff": 0.00012230873107910156,
     "sd_diff": 5.967993749142595e-05,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 8.0108642578125e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.18798828125,
     "mean_lora": 0.21630859375,
     "mean_diff": 0.0283203125,
     "median_diff": 0.0283203125,
     "sd_diff": 0.07043446453225376,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.021484375,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 2.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 4.5,
     "mean_lora": 4.5,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 1.4142135623730951,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 346.55049896240234,
     "mean_lora": 243.04861450195312,
     "mean_diff": -103.50188446044922,
     "median_diff": -103.50188446044922,
     "sd_diff": 9.773461698222993,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -110.41276550292969,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 1.8489181995391846,
     "mean_lora": 2.101850390434265,
     "mean_diff": 0.25293219089508057,
     "median_diff": 0.25293219089508057,
     "sd_diff": 0.4411997851204064,
     "n_up": 1,
     "n_down": 1,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.014068117830902338,
     "mean_lora": 0.015253940597176552,
     "mean_diff": 0.0011858227662742138,
     "median_diff": 0.0011858227662742138,
     "sd_diff": 0.004719134554015722,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.002151109278202057,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.05788514390587807,
     "mean_lora": 0.058558493852615356,
     "mean_diff": 0.0006733499467372894,
     "median_diff": 0.0006733499467372894,
     "sd_diff": 0.0007991938098196365,
     "n_up": 2,
     "n_down": 0,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.00010823458433151245,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.9789426028728485,
     "mean_lora": 0.983062207698822,
     "mean_diff": 0.004119604825973511,
     "median_diff": 0.004119604825973511,
     "sd_diff": 0.017503796920816845,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.008257448673248291,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.179262176156044,
     "mean_lora": 0.16979626566171646,
     "mean_diff": -0.009465910494327545,
     "median_diff": -0.009465910494327545,
     "sd_diff": 0.010229345698245686,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.002232670783996582,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "base",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 9.465217590332031e-05,
     "mean_lora": 0.0007181167602539062,
     "mean_diff": 0.0006234645843505859,
     "median_diff": 0.0006234645843505859,
     "sd_diff": 0.00082169495856839,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 4.2438507080078125e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.18798828125,
     "mean_lora": 0.177734375,
     "mean_diff": -0.01025390625,
     "median_diff": -0.01025390625,
     "sd_diff": 0.05179004745018659,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.046875,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 4.5,
     "mean_lora": 5.0,
     "mean_diff": 0.5,
     "median_diff": 0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 1,
     "n_down": 0,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 346.55049896240234,
     "mean_lora": 384.08040618896484,
     "mean_diff": 37.5299072265625,
     "median_diff": 37.5299072265625,
     "sd_diff": 25.43927130753165,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 19.5416259765625,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 1.8489181995391846,
     "mean_lora": 1.8369418382644653,
     "mean_diff": -0.011976361274719238,
     "median_diff": -0.011976361274719238,
     "sd_diff": 0.043093129553660625,
     "n_up": 1,
     "n_down": 1,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.014068117830902338,
     "mean_lora": 0.013498123735189438,
     "mean_diff": -0.0005699940957129002,
     "median_diff": -0.0005699940957129002,
     "sd_diff": 0.0008048013163051093,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -9.136274456977844e-07,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.05788514390587807,
     "mean_lora": 0.057233404368162155,
     "mean_diff": -0.0006517395377159119,
     "median_diff": -0.0006517395377159119,
     "sd_diff": 0.0006915033435182384,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.00016277283430099487,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.9789426028728485,
     "mean_lora": 0.9787061214447021,
     "mean_diff": -0.0002364814281463623,
     "median_diff": -0.0002364814281463623,
     "sd_diff": 0.0004357562667541334,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 7.164478302001953e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.179262176156044,
     "mean_lora": 0.17301753163337708,
     "mean_diff": -0.006244644522666931,
     "median_diff": -0.006244644522666931,
     "sd_diff": 0.005232805197142815,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.009944796562194824,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "base",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 9.465217590332031e-05,
     "mean_diff": -9.894371032714844e-05,
     "median_diff": -9.894371032714844e-05,
     "sd_diff": 0.00024107997348231386,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 7.152557373046875e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.18798828125,
     "mean_diff": -0.0283203125,
     "median_diff": -0.0283203125,
     "sd_diff": 0.07043446453225376,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.021484375,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 346.55049896240234,
     "mean_diff": 328.54881286621094,
     "median_diff": 328.54881286621094,
     "sd_diff": 287.8928894766053,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 124.97779846191406,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 1.8489181995391846,
     "mean_diff": -0.3422030210494995,
     "median_diff": -0.3422030210494995,
     "sd_diff": 0.43753570669826336,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.014068117830902338,
     "mean_diff": -0.005019566509872675,
     "median_diff": -0.005019566509872675,
     "sd_diff": 0.007113240185561498,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 1.0253861546516418e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.05788514390587807,
     "mean_diff": -0.0028828419744968414,
     "median_diff": -0.0028828419744968414,
     "sd_diff": 0.004879156259643967,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.006332926452159882,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.9789426028728485,
     "mean_diff": -0.003659844398498535,
     "median_diff": -0.003659844398498535,
     "sd_diff": 0.010139520227356843,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0035098791122436523,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.179262176156044,
     "mean_diff": 0.020052507519721985,
     "median_diff": 0.020052507519721985,
     "sd_diff": 0.004174835005822353,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.01710045337677002,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "videorepa",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 0.00021696090698242188,
     "mean_diff": 2.3365020751953125e-05,
     "median_diff": 2.3365020751953125e-05,
     "sd_diff": 0.00018140003599088791,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0001049041748046875,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.21630859375,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 2.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 243.04861450195312,
     "mean_diff": 225.04692840576172,
     "median_diff": 225.04692840576172,
     "sd_diff": 297.6663511748283,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 435.52882385253906,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 2.101850390434265,
     "mean_diff": -0.08927083015441895,
     "median_diff": -0.08927083015441895,
     "sd_diff": 0.0036640784221430834,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.015253940597176552,
     "mean_diff": -0.003833743743598461,
     "median_diff": -0.003833743743598461,
     "sd_diff": 0.0023941056315457767,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.005526632070541382,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.058558493852615356,
     "mean_diff": -0.002209492027759552,
     "median_diff": -0.002209492027759552,
     "sd_diff": 0.005678350069463604,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0018057078123092651,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.983062207698822,
     "mean_diff": 0.0004597604274749756,
     "median_diff": 0.0004597604274749756,
     "sd_diff": 0.007364276693460003,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.00566709041595459,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.16979626566171646,
     "mean_diff": 0.01058659702539444,
     "median_diff": 0.01058659702539444,
     "sd_diff": 0.006054510692423333,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.006305411458015442,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 0.0007181167602539062,
     "mean_diff": 0.0005245208740234375,
     "median_diff": 0.0005245208740234375,
     "sd_diff": 0.0010627749320507038,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0012760162353515625,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.177734375,
     "mean_diff": -0.03857421875,
     "median_diff": -0.03857421875,
     "sd_diff": 0.12222451198244035,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0478515625,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 5.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 384.08040618896484,
     "mean_diff": 366.07872009277344,
     "median_diff": 366.07872009277344,
     "sd_diff": 262.45361816907365,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 180.49598693847656,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 1.8369418382644653,
     "mean_diff": -0.35417938232421875,
     "median_diff": -0.35417938232421875,
     "sd_diff": 0.39444257714460274,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.013498123735189438,
     "mean_diff": -0.005589560605585575,
     "median_diff": -0.005589560605585575,
     "sd_diff": 0.0063084388692563895,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0011288207024335861,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.057233404368162155,
     "mean_diff": -0.0035345815122127533,
     "median_diff": -0.0035345815122127533,
     "sd_diff": 0.0055706596031622055,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0074736326932907104,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.9787061214447021,
     "mean_diff": -0.0038963258266448975,
     "median_diff": -0.0038963258266448975,
     "sd_diff": 0.00970376396060271,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.002965271472930908,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.17301753163337708,
     "mean_diff": 0.013807862997055054,
     "median_diff": 0.013807862997055054,
     "sd_diff": 0.001057970191320462,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.014555960893630981,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  }
 ],
 "jepa_sign": 1.0,
 "note": "짝 = 같은 prompt·seed. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음. adj = Δmetric ~ Δu_mag 회귀 절편 (짝 적으면 subset)."
}
- GPU-h: 0.58
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-16T15:50:51Z — 판단 불가
- 결론: aprx_vjs_loss − base (짝 2): PC -0.0103 (p 1, u_mag 보정 -0.0469 p 1), SA 0.000623 (p 0.5) | baseline: SA 0 PC 0 VP2 PC 5 VJS 18 u_mag 2.19; base: SA 0 PC 0 VP2 PC 4.5 VJS 347 u_mag 1.85; videorepa: SA 0 PC 0 VP2 PC 4.5 VJS 243 u_mag 2.1; aprx_vjs_loss: SA 0 PC 0 VP2 PC 5 VJS 384 u_mag 1.84
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 짝 차이 > 0 (부호 p<0.05), SA 평균 차이 ≥ 0, u_mag 보정 효과 > 0 (짝 < 6 이면 판단 불가)
- 값: {
 "arms": {
  "baseline": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 18.001686096191406,
   "u_mag_mean": 2.191121220588684,
   "lpmc_trans_mean": 0.019087684340775013,
   "clip_text_mean": 0.15920966863632202
  },
  "base": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 4.5,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 346.55049896240234,
   "u_mag_mean": 1.8489181995391846,
   "lpmc_trans_mean": 0.014068117830902338,
   "clip_text_mean": 0.179262176156044
  },
  "videorepa": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 2.5,
   "videophy2_PC_mean": 4.5,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 243.04861450195312,
   "u_mag_mean": 2.101850390434265,
   "lpmc_trans_mean": 0.015253940597176552,
   "clip_text_mean": 0.16979626566171646
  },
  "aprx_vjs_loss": {
   "n_videos": 2,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_n": 2,
   "videophy2_SA_mean": 3.0,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 2,
   "vjs_mean": 384.08040618896484,
   "u_mag_mean": 1.8369418382644653,
   "lpmc_trans_mean": 0.013498123735189438,
   "clip_text_mean": 0.17301753163337708
  }
 },
 "refs": [
  "base",
  "baseline"
 ],
 "comparisons": [
  {
   "arm": "videorepa",
   "ref": "base",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 9.465217590332031e-05,
     "mean_lora": 0.00021696090698242188,
     "mean_diff": 0.00012230873107910156,
     "median_diff": 0.00012230873107910156,
     "sd_diff": 5.967993749142595e-05,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 8.0108642578125e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.18798828125,
     "mean_lora": 0.21630859375,
     "mean_diff": 0.0283203125,
     "median_diff": 0.0283203125,
     "sd_diff": 0.07043446453225376,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.021484375,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 2.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 4.5,
     "mean_lora": 4.5,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 1.4142135623730951,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 346.55049896240234,
     "mean_lora": 243.04861450195312,
     "mean_diff": -103.50188446044922,
     "median_diff": -103.50188446044922,
     "sd_diff": 9.773461698222993,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -110.41276550292969,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 1.8489181995391846,
     "mean_lora": 2.101850390434265,
     "mean_diff": 0.25293219089508057,
     "median_diff": 0.25293219089508057,
     "sd_diff": 0.4411997851204064,
     "n_up": 1,
     "n_down": 1,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.014068117830902338,
     "mean_lora": 0.015253940597176552,
     "mean_diff": 0.0011858227662742138,
     "median_diff": 0.0011858227662742138,
     "sd_diff": 0.004719134554015722,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.002151109278202057,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.05788514390587807,
     "mean_lora": 0.058558493852615356,
     "mean_diff": 0.0006733499467372894,
     "median_diff": 0.0006733499467372894,
     "sd_diff": 0.0007991938098196365,
     "n_up": 2,
     "n_down": 0,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.00010823458433151245,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.9789426028728485,
     "mean_lora": 0.983062207698822,
     "mean_diff": 0.004119604825973511,
     "median_diff": 0.004119604825973511,
     "sd_diff": 0.017503796920816845,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.008257448673248291,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.179262176156044,
     "mean_lora": 0.16979626566171646,
     "mean_diff": -0.009465910494327545,
     "median_diff": -0.009465910494327545,
     "sd_diff": 0.010229345698245686,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.002232670783996582,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "base",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 9.465217590332031e-05,
     "mean_lora": 0.0007181167602539062,
     "mean_diff": 0.0006234645843505859,
     "median_diff": 0.0006234645843505859,
     "sd_diff": 0.00082169495856839,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 4.2438507080078125e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.18798828125,
     "mean_lora": 0.177734375,
     "mean_diff": -0.01025390625,
     "median_diff": -0.01025390625,
     "sd_diff": 0.05179004745018659,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.046875,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 4.5,
     "mean_lora": 5.0,
     "mean_diff": 0.5,
     "median_diff": 0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 1,
     "n_down": 0,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 346.55049896240234,
     "mean_lora": 384.08040618896484,
     "mean_diff": 37.5299072265625,
     "median_diff": 37.5299072265625,
     "sd_diff": 25.43927130753165,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 19.5416259765625,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 1.8489181995391846,
     "mean_lora": 1.8369418382644653,
     "mean_diff": -0.011976361274719238,
     "median_diff": -0.011976361274719238,
     "sd_diff": 0.043093129553660625,
     "n_up": 1,
     "n_down": 1,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.014068117830902338,
     "mean_lora": 0.013498123735189438,
     "mean_diff": -0.0005699940957129002,
     "median_diff": -0.0005699940957129002,
     "sd_diff": 0.0008048013163051093,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -9.136274456977844e-07,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.05788514390587807,
     "mean_lora": 0.057233404368162155,
     "mean_diff": -0.0006517395377159119,
     "median_diff": -0.0006517395377159119,
     "sd_diff": 0.0006915033435182384,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.00016277283430099487,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.9789426028728485,
     "mean_lora": 0.9787061214447021,
     "mean_diff": -0.0002364814281463623,
     "median_diff": -0.0002364814281463623,
     "sd_diff": 0.0004357562667541334,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 7.164478302001953e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.179262176156044,
     "mean_lora": 0.17301753163337708,
     "mean_diff": -0.006244644522666931,
     "median_diff": -0.006244644522666931,
     "sd_diff": 0.005232805197142815,
     "n_up": 0,
     "n_down": 2,
     "n_better": 0,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.009944796562194824,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "base",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 9.465217590332031e-05,
     "mean_diff": -9.894371032714844e-05,
     "median_diff": -9.894371032714844e-05,
     "sd_diff": 0.00024107997348231386,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 7.152557373046875e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.18798828125,
     "mean_diff": -0.0283203125,
     "median_diff": -0.0283203125,
     "sd_diff": 0.07043446453225376,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.021484375,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 346.55049896240234,
     "mean_diff": 328.54881286621094,
     "median_diff": 328.54881286621094,
     "sd_diff": 287.8928894766053,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 124.97779846191406,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 1.8489181995391846,
     "mean_diff": -0.3422030210494995,
     "median_diff": -0.3422030210494995,
     "sd_diff": 0.43753570669826336,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.014068117830902338,
     "mean_diff": -0.005019566509872675,
     "median_diff": -0.005019566509872675,
     "sd_diff": 0.007113240185561498,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 1.0253861546516418e-05,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.05788514390587807,
     "mean_diff": -0.0028828419744968414,
     "median_diff": -0.0028828419744968414,
     "sd_diff": 0.004879156259643967,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.006332926452159882,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.9789426028728485,
     "mean_diff": -0.003659844398498535,
     "median_diff": -0.003659844398498535,
     "sd_diff": 0.010139520227356843,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0035098791122436523,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.179262176156044,
     "mean_diff": 0.020052507519721985,
     "median_diff": 0.020052507519721985,
     "sd_diff": 0.004174835005822353,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.01710045337677002,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "videorepa",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 0.00021696090698242188,
     "mean_diff": 2.3365020751953125e-05,
     "median_diff": 2.3365020751953125e-05,
     "sd_diff": 0.00018140003599088791,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0001049041748046875,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.21630859375,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 2.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -1.0,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.7071067811865476,
     "n_up": 0,
     "n_down": 1,
     "n_better": 0,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 243.04861450195312,
     "mean_diff": 225.04692840576172,
     "median_diff": 225.04692840576172,
     "sd_diff": 297.6663511748283,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 435.52882385253906,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 2.101850390434265,
     "mean_diff": -0.08927083015441895,
     "median_diff": -0.08927083015441895,
     "sd_diff": 0.0036640784221430834,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.015253940597176552,
     "mean_diff": -0.003833743743598461,
     "median_diff": -0.003833743743598461,
     "sd_diff": 0.0023941056315457767,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.005526632070541382,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.058558493852615356,
     "mean_diff": -0.002209492027759552,
     "median_diff": -0.002209492027759552,
     "sd_diff": 0.005678350069463604,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0018057078123092651,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.983062207698822,
     "mean_diff": 0.0004597604274749756,
     "median_diff": 0.0004597604274749756,
     "sd_diff": 0.007364276693460003,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.00566709041595459,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.16979626566171646,
     "mean_diff": 0.01058659702539444,
     "median_diff": 0.01058659702539444,
     "sd_diff": 0.006054510692423333,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.006305411458015442,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "baseline",
   "n_pairs": 2,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.00019359588623046875,
     "mean_lora": 0.0007181167602539062,
     "mean_diff": 0.0005245208740234375,
     "median_diff": 0.0005245208740234375,
     "sd_diff": 0.0010627749320507038,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0012760162353515625,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.21630859375,
     "mean_lora": 0.177734375,
     "mean_diff": -0.03857421875,
     "median_diff": -0.03857421875,
     "sd_diff": 0.12222451198244035,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0478515625,
      "slope": null,
      "p": 1.0
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 3.0,
     "mean_lora": 3.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 5.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.0,
      "slope": null,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 18.001686096191406,
     "mean_lora": 384.08040618896484,
     "mean_diff": 366.07872009277344,
     "median_diff": 366.07872009277344,
     "sd_diff": 262.45361816907365,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "exact VJS",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 180.49598693847656,
      "slope": null,
      "p": 1.0
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 2.191121220588684,
     "mean_lora": 1.8369418382644653,
     "mean_diff": -0.35417938232421875,
     "median_diff": -0.35417938232421875,
     "sd_diff": 0.39444257714460274,
     "n_up": 0,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.019087684340775013,
     "mean_lora": 0.013498123735189438,
     "mean_diff": -0.005589560605585575,
     "median_diff": -0.005589560605585575,
     "sd_diff": 0.0063084388692563895,
     "n_up": 0,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "LPMC translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0011288207024335861,
      "slope": null,
      "p": 1.0
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.06076798588037491,
     "mean_lora": 0.057233404368162155,
     "mean_diff": -0.0035345815122127533,
     "median_diff": -0.0035345815122127533,
     "sd_diff": 0.0055706596031622055,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "PGML translation",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": -0.0074736326932907104,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.982602447271347,
     "mean_lora": 0.9787061214447021,
     "mean_diff": -0.0038963258266448975,
     "median_diff": -0.0038963258266448975,
     "sd_diff": 0.00970376396060271,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "CLIP Temporal",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.002965271472930908,
      "slope": null,
      "p": 1.0
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 2,
     "n_dropped_invalid": 0,
     "mean_base": 0.15920966863632202,
     "mean_lora": 0.17301753163337708,
     "mean_diff": 0.013807862997055054,
     "median_diff": 0.013807862997055054,
     "sd_diff": 0.001057970191320462,
     "n_up": 2,
     "n_down": 0,
     "n_better": 2,
     "sign_p": 0.5,
     "wilcoxon_p": 0.5,
     "name": "CLIP text score",
     "adj": {
      "method": "subset",
      "n": 1,
      "effect": 0.014555960893630981,
      "slope": null,
      "p": 1.0
     }
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  }
 ],
 "jepa_sign": 1.0,
 "note": "짝 = 같은 prompt·seed. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음. adj = Δmetric ~ Δu_mag 회귀 절편 (짝 적으면 subset)."
}
- GPU-h: 0.00
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B10: 근사 VJS 개선 — js_gd 근사 (rSVD top-k) 의 k·p·q 를 바꾸면 정확 VJS 의 경향·그룹 안 순서를 재현하는가 (같은 B7 video) — 2026-11-16T16:45:05Z — 중단
- 결론: b10_approx 가 신호로 멈춤 rc=143 (같은 명령으로 이어서)
- 판정 기준: arm 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음 (짝 방향 = 모든 짝 부호 −1/0/+1); 목록의 video·짝이 빠진 arm 은 판단 불가; verdict = 어떤 arm 이 예
- 값: null
- GPU-h: 0.04
- 결과: `workdir/online/physical_aware/B10/eval/B10.json`

## [online] B10: 근사 VJS 개선 — js_gd 근사 (rSVD top-k) 의 k·p·q 를 바꾸면 정확 VJS 의 경향·그룹 안 순서를 재현하는가 (같은 B7 video) — 2026-11-16T17:08:35Z — 아니오
- 결론: exact: 짝 15/20 (p 0.0414) 방향 Possible; js_k3_p2_q2_fd1e-4: rho_P 0.767 (scene 뺌 0.52), 짝 일치 0.65, 짝 12/20 (p 0.503), 판정 아니오 / scene 정규화 아니오, 1.17 s/video, 6.4 GB; js_k9_p2_q2_fd1e-4: rho_P 0.844 (scene 뺌 0.774), 짝 일치 0.75, 짝 14/20 (p 0.115), 판정 아니오 / scene 정규화 아니오, 2.45 s/video, 6.47 GB; js_k3_p2_q4_fd1e-4: rho_P 0.792 (scene 뺌 0.478), 짝 일치 0.65, 짝 12/20 (p 0.503), 판정 아니오 / scene 정규화 아니오, 1.88 s/video, 6.4 GB; js_k16_p2_q2_fd1e-4: rho_P 0.883 (scene 뺌 0.695), 짝 일치 0.65, 짝 12/20 (p 0.503), 판정 아니오 / scene 정규화 아니오, 3.94 s/video, 6.55 GB; js_k32_p2_q2_fd1e-4: rho_P 0.913 (scene 뺌 0.568), 짝 일치 0.7, 짝 13/20 (p 0.263), 판정 아니오 / scene 정규화 아니오, 7.4 s/video, 7.09 GB; js_k64_p2_q2_fd1e-4: rho_P 0.941 (scene 뺌 0.364), 짝 일치 0.65, 짝 12/20 (p 0.503), 판정 아니오 / scene 정규화 아니오, 14.3 s/video, 8.21 GB; b7_k3_p2_q1_fd0.001: rho_P 0.782 (scene 뺌 0.617), 짝 일치 0.7, 짝 9/20 (p 0.824), 판정 아니오 / scene 정규화 아니오, 0.966 s/video, 6.41 GB; 정확 top-k 기준선 (rSVD 가 완벽할 때의 값) 이 처음 예가 되는 k = 768
- 판정 기준: arm 마다 예 = (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 p<0.05 여부·평균 짝 diff 방향) 이 정확과 같음 (짝 방향 = 모든 짝 부호 −1/0/+1); 목록의 video·짝이 빠진 arm 은 판단 불가; verdict = 어떤 arm 이 예
- 값: {"arms": {"js_k3_p2_q2_fd1e-4": {"spearman_possible": 0.7669172932330827, "a_pass": false, "pair_direction_agreement": 0.65, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.5203007518796993, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 1.1679666666666668, "peak_vram_mib": 6555.0, "n_videos": 40}, "js_k9_p2_q2_fd1e-4": {"spearman_possible": 0.843609022556391, "a_pass": true, "pair_direction_agreement": 0.75, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.7744360902255639, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 2.453033333333333, "peak_vram_mib": 6627.0, "n_videos": 40}, "js_k3_p2_q4_fd1e-4": {"spearman_possible": 0.7924812030075188, "a_pass": false, "pair_direction_agreement": 0.65, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.4781954887218045, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 1.8820000000000001, "peak_vram_mib": 6555.0, "n_videos": 40}, "js_k16_p2_q2_fd1e-4": {"spearman_possible": 0.8827067669172932, "a_pass": true, "pair_direction_agreement": 0.65, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.6947368421052632, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 3.9371333333333336, "peak_vram_mib": 6711.0, "n_videos": 40}, "js_k32_p2_q2_fd1e-4": {"spearman_possible": 0.912781954887218, "a_pass": true, "pair_direction_agreement": 0.7, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.5684210526315789, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 7.400966666666666, "peak_vram_mib": 7262.0, "n_videos": 40}, "js_k64_p2_q2_fd1e-4": {"spearman_possible": 0.9413533834586466, "a_pass": true, "pair_direction_agreement": 0.65, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.36390977443609024, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 14.276366666666666, "peak_vram_mib": 8402.0, "n_videos": 40}, "b7_k3_p2_q1_fd0.001": {"spearman_possible": 0.7819548872180451, "a_pass": false, "pair_direction_agreement": 0.7, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.6165413533834586, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": 0.9663333333333333, "peak_vram_mib": 6567.0, "n_videos": 40}, "exact_top3": {"spearman_possible": 0.7308270676691729, "a_pass": false, "pair_direction_agreement": 0.5, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.45112781954887216, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top9": {"spearman_possible": 0.8285714285714286, "a_pass": true, "pair_direction_agreement": 0.5, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.6150375939849624, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top16": {"spearman_possible": 0.8616541353383459, "a_pass": true, "pair_direction_agreement": 0.6, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.6902255639097744, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top32": {"spearman_possible": 0.8781954887218045, "a_pass": true, "pair_direction_agreement": 0.65, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.7022556390977444, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top64": {"spearman_possible": 0.924812030075188, "a_pass": true, "pair_direction_agreement": 0.7, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.7353383458646616, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top128": {"spearman_possible": 0.9714285714285714, "a_pass": true, "pair_direction_agreement": 0.7, "b_pass": false, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.7488721804511278, "a_scene_pass": false, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top256": {"spearman_possible": 0.9849624060150376, "a_pass": true, "pair_direction_agreement": 0.85, "b_pass": true, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.8300751879699249, "a_scene_pass": true, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top512": {"spearman_possible": 0.9969924812030075, "a_pass": true, "pair_direction_agreement": 0.95, "b_pass": true, "trend_significant": false, "trend_direction": "Possible", "c_pass": false, "complete": true, "verdict": "아니오", "spearman_scene_centered_possible": 0.9007518796992481, "a_scene_pass": true, "verdict_scene_norm": "아니오", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top768": {"spearman_possible": 0.9984962406015038, "a_pass": true, "pair_direction_agreement": 1.0, "b_pass": true, "trend_significant": true, "trend_direction": "Possible", "c_pass": true, "complete": true, "verdict": "예", "spearman_scene_centered_possible": 0.9849624060150376, "a_scene_pass": true, "verdict_scene_norm": "예", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}, "exact_top1024": {"spearman_possible": 1.0, "a_pass": true, "pair_direction_agreement": 1.0, "b_pass": true, "trend_significant": true, "trend_direction": "Possible", "c_pass": true, "complete": true, "verdict": "예", "spearman_scene_centered_possible": 1.0, "a_scene_pass": true, "verdict_scene_norm": "예", "time_s_per_video": null, "peak_vram_mib": null, "n_videos": 40}}, "verdict_scene_norm": "아니오", "topk_baseline_first_pass_k": 768}
- GPU-h: 0.39
- 결과: `workdir/online/physical_aware/B10/eval/B10.json`

## [online] B6_jsgd: 근사 VJS Main 전체 (js_gd 기준 config) — 근사 JEPA-SCORE (rSVD top-k) 가 물리 타당·위반을 가르는가, 정확 score 와 얼마나 가깝고 싼가 — 2026-11-16T17:58:46Z — 아니오
- 결론: k=3: 높은 쪽 Possible, 짝 280/506 타당>위반 (평균 diff 0.103, 부호 p 0.0184), scene 137/253 (p 0.209), AUROC 0.522, 1.18 s/video, 6.41 GB
- 판정 기준: 예 = 어떤 k 에서 근사 score 가 B2 기준 (부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치) 을 만족; 보조 = k 마다 Spearman (근사 대 정확)·시간·VRAM
- 값: {"k3": {"n_scored": 1012, "n_pairs": 506, "pairs_possible_gt_impossible": 280, "mean_diff": 0.10253801647382291, "pair_sign_p": 0.018378153460978642, "n_scene_complete": 253, "scene_possible_gt": 137, "scene_sign_p": 0.20852618262679137, "auroc_all_videos": 0.5224655907762971, "direction": "Possible", "time_s_per_video": 1.1797065217391305, "peak_vram_mib": 6567.0, "b2_verdict": "아니오"}}
- GPU-h: 0.64
- 결과: `workdir/online/physical_aware/B6_jsgd/B6_jsgd.json`

## [online] B11: VJS 짝 판정 타당성 — 같은 prompt 생성 영상 짝에서 VJS 승패 = VideoPhy PC 승패? (+ 합성 위반 보조) — 2026-11-16T19:46:30Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 %, 이항 p (양쪽, H0 50 %) < 0.05, top-vs-bottom VJS 짝 PC 일치율 ≥ 60 %; 유효 짝 < 30 이면 판단 불가; Part 2 는 보조
- 값: null
- GPU-h: 0.14
- 결과: `workdir/online/physical_aware/B11/eval/B11.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-16T20:32:48Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 판단 불가)
- 값: null
- GPU-h: 0.85
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-16T22:49:20Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 판단 불가)
- 값: null
- GPU-h: 2.27
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B11: VJS 짝 판정 타당성 — 같은 prompt 생성 영상 짝에서 VJS 승패 = VideoPhy PC 승패? (+ 합성 위반 보조) — 2026-11-16T23:16:08Z — 실패
- 결론: u_mag 지표 실패
- 판정 기준: 예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 %, 이항 p (양쪽, H0 50 %) < 0.05, top-vs-bottom VJS 짝 PC 일치율 ≥ 60 %; 유효 짝 < 30 이면 판단 불가; Part 2 는 보조
- 값: null
- GPU-h: 3.49
- 결과: `workdir/online/physical_aware/B11/eval/B11.json`

## [online] B11: VJS 짝 판정 타당성 — 같은 prompt 생성 영상 짝에서 VJS 승패 = VideoPhy PC 승패? (+ 합성 위반 보조) — 2026-11-17T00:56:55Z — 아니오
- 결론: 짝 일치율 0.509 (57/112, 기준 ≥ 0.6) 미달, 이항 p 0.925 (≥ 0.05), top-vs-bottom 0.556 (10/18) 미달; 참고 순열 p (prompt 안 VJS 섞기, 양쪽) 0.943 | videophy_pc: 짝 57/112 = 0.509 (이항 p 0.925, 순열 p 0.943), u_mag 맞춤 30/56 = 0.536, top-bottom 10/18 = 0.556, τ 평균 0.0198 | videophy2_pc: 짝 9/22 = 0.409 (이항 p 0.523, 순열 p 0.625), u_mag 맞춤 6/11 = 0.545, top-bottom 2/4 = 0.5, τ 평균 -0.117 | Part 2 (보조) reverse: VJS 원본>위반 1/5, PC 3/5; freeze: VJS 원본>위반 1/5, PC 3/5; teleport: VJS 원본>위반 1/5, PC 2/5; vanish: VJS 원본>위반 0/5, PC 4/5
- 판정 기준: 예 = Part 1 VideoPhy PC 짝 방향 일치율 ≥ 60 %, 이항 p (양쪽, H0 50 %) < 0.05, top-vs-bottom VJS 짝 PC 일치율 ≥ 60 %; 유효 짝 < 30 이면 판단 불가; Part 2 는 보조
- 값: {
 "verdict": {
  "verdict": "아니오",
  "reason": "짝 일치율 0.509 (57/112, 기준 ≥ 0.6) 미달, 이항 p 0.925 (≥ 0.05), top-vs-bottom 0.556 (10/18) 미달; 참고 순열 p (prompt 안 VJS 섞기, 양쪽) 0.943",
  "min_pairs": 30,
  "definition": "짝 = 같은 prompt 의 유효 영상 C(n,2); 방향 sign(ΔVJS)·sign(ΔPC); 동점 (어느 한쪽 0) 은 빼고 셈; 일치율 = 같은 부호/유효 짝; 판정 예 = VideoPhy PC 일치율 ≥ 0.6, 이항 p (양쪽, H0 0.5) < 0.05, top-vs-bottom VJS 짝 일치율 ≥ 0.6; 유효 짝 < min_pairs 면 판단 불가; Part 2 (합성 위반) 는 보조"
 },
 "part1": {
  "definition": "짝 = 같은 prompt 의 유효 영상 C(n,2); 방향 sign(ΔVJS)·sign(ΔPC); 동점 (어느 한쪽 0) 은 빼고 셈; 일치율 = 같은 부호/유효 짝; 판정 예 = VideoPhy PC 일치율 ≥ 0.6, 이항 p (양쪽, H0 0.5) < 0.05, top-vs-bottom VJS 짝 일치율 ≥ 0.6; 유효 짝 < min_pairs 면 판단 불가; Part 2 (합성 위반) 는 보조",
  "vjs_sign": 1,
  "n_videos": 80,
  "n_prompts": 20,
  "n_missing": {
   "vjs": 0,
   "vp_pc": 0,
   "vp2_pc": 0,
   "u_mag": 0
  },
  "evaluators": {
   "videophy_pc": {
    "all": {
     "n_pairs": 120,
     "n_valid": 112,
     "n_tie_vjs": 0,
     "n_tie_eval": 8,
     "agree": 57,
     "rate": 0.5089285714285714,
     "binom_p": 0.9247750936572267,
     "binom_p_greater": 0.4623875468286133,
     "perm_p_greater": 0.46465353464653536,
     "perm_p_two": 0.9426057394260574,
     "n_perm": 10000
    },
    "prompt_level": {
     "n_prompts": 20,
     "mean_rate": 0.5116666666666666,
     "n_above": 9,
     "n_below": 9,
     "n_half": 2,
     "sign_p": 1.0
    },
    "kendall": {
     "n_prompts": 20,
     "mean": 0.019848170500344393,
     "median": 0.0,
     "n_pos": 9,
     "n_neg": 9,
     "sign_p": 1.0,
     "wilcoxon_p": 0.8955329031670437,
     "by_prompt": {
      "vp000": 0.6666666666666669,
      "vp017": -0.18257418583505539,
      "vp034": -0.6666666666666669,
      "vp052": -0.6666666666666669,
      "vp069": 0.18257418583505539,
      "vp086": -0.5477225575051662,
      "vp103": 0.0,
      "vp120": -0.3333333333333334,
      "vp138": 0.3333333333333334,
      "vp155": 0.18257418583505539,
      "vp172": 0.9128709291752769,
      "vp189": -0.6666666666666669,
      "vp206": 1.0,
      "vp224": -0.5477225575051662,
      "vp241": -0.18257418583505539,
      "vp258": -0.6666666666666669,
      "vp275": 0.3333333333333334,
      "vp292": 0.3333333333333334,
      "vp310": 0.9128709291752769,
      "vp327": 0.0
     }
    },
    "umag_matched": {
     "threshold": 0.5687528699636459,
     "n_candidates": 112,
     "n_pairs": 56,
     "n_valid": 56,
     "n_tie_vjs": 0,
     "n_tie_eval": 0,
     "agree": 30,
     "rate": 0.5357142857142857,
     "binom_p": 0.6888797607233395,
     "binom_p_greater": 0.3444398803616697
    },
    "top_bottom": {
     "n_prompts": 20,
     "n_valid": 18,
     "n_tie_eval": 2,
     "agree": 10,
     "rate": 0.5555555555555556,
     "binom_p": 0.8145294189453125,
     "binom_p_greater": 0.40726470947265625,
     "rows": [
      {
       "prompt_id": "vp000",
       "top": "vp000_s0",
       "bottom": "vp000_s1",
       "d_vjs": 417.9076232910156,
       "d_ev": 0.1630859375,
       "agree": true
      },
      {
       "prompt_id": "vp017",
       "top": "vp017_s1",
       "bottom": "vp017_s3",
       "d_vjs": 220.673583984375,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp034",
       "top": "vp034_s0",
       "bottom": "vp034_s2",
       "d_vjs": 382.55859375,
       "d_ev": -0.0869140625,
       "agree": false
      },
      {
       "prompt_id": "vp052",
       "top": "vp052_s0",
       "bottom": "vp052_s1",
       "d_vjs": 198.94583129882812,
       "d_ev": -0.1068115234375,
       "agree": false
      },
      {
       "prompt_id": "vp069",
       "top": "vp069_s0",
       "bottom": "vp069_s1",
       "d_vjs": 276.63592529296875,
       "d_ev": 0.05322265625,
       "agree": true
      },
      {
       "prompt_id": "vp086",
       "top": "vp086_s1",
       "bottom": "vp086_s3",
       "d_vjs": 397.47418212890625,
       "d_ev": -0.0625,
       "agree": false
      },
      {
       "prompt_id": "vp103",
       "top": "vp103_s3",
       "bottom": "vp103_s0",
       "d_vjs": 276.6538543701172,
       "d_ev": 0.244140625,
       "agree": true
      },
      {
       "prompt_id": "vp120",
       "top": "vp120_s1",
       "bottom": "vp120_s2",
       "d_vjs": 472.2169189453125,
       "d_ev": -0.05859375,
       "agree": false
      },
      {
       "prompt_id": "vp138",
       "top": "vp138_s0",
       "bottom": "vp138_s2",
       "d_vjs": 487.92535400390625,
       "d_ev": 0.029296875,
       "agree": true
      },
      {
       "prompt_id": "vp155",
       "top": "vp155_s0",
       "bottom": "vp155_s1",
       "d_vjs": 512.6058349609375,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp172",
       "top": "vp172_s3",
       "bottom": "vp172_s2",
       "d_vjs": 273.0596008300781,
       "d_ev": 0.162109375,
       "agree": true
      },
      {
       "prompt_id": "vp189",
       "top": "vp189_s3",
       "bottom": "vp189_s2",
       "d_vjs": 609.2134704589844,
       "d_ev": -0.14990234375,
       "agree": false
      },
      {
       "prompt_id": "vp206",
       "top": "vp206_s3",
       "bottom": "vp206_s1",
       "d_vjs": 776.0985412597656,
       "d_ev": 0.3515625,
       "agree": true
      },
      {
       "prompt_id": "vp224",
       "top": "vp224_s3",
       "bottom": "vp224_s1",
       "d_vjs": 432.2232666015625,
       "d_ev": -0.2529296875,
       "agree": false
      },
      {
       "prompt_id": "vp241",
       "top": "vp241_s3",
       "bottom": "vp241_s1",
       "d_vjs": 616.2715759277344,
       "d_ev": -0.07421875,
       "agree": false
      },
      {
       "prompt_id": "vp258",
       "top": "vp258_s3",
       "bottom": "vp258_s1",
       "d_vjs": 413.90411376953125,
       "d_ev": -0.1376953125,
       "agree": false
      },
      {
       "prompt_id": "vp275",
       "top": "vp275_s0",
       "bottom": "vp275_s1",
       "d_vjs": 308.4659423828125,
       "d_ev": 0.1123046875,
       "agree": true
      },
      {
       "prompt_id": "vp292",
       "top": "vp292_s2",
       "bottom": "vp292_s0",
       "d_vjs": 539.2642517089844,
       "d_ev": 0.0927734375,
       "agree": true
      },
      {
       "prompt_id": "vp310",
       "top": "vp310_s3",
       "bottom": "vp310_s2",
       "d_vjs": 804.8256530761719,
       "d_ev": 0.2548828125,
       "agree": true
      },
      {
       "prompt_id": "vp327",
       "top": "vp327_s3",
       "bottom": "vp327_s1",
       "d_vjs": 586.7523345947266,
       "d_ev": 0.123046875,
       "agree": true
      }
     ]
    }
   },
   "videophy2_pc": {
    "all": {
     "n_pairs": 120,
     "n_valid": 22,
     "n_tie_vjs": 0,
     "n_tie_eval": 98,
     "agree": 9,
     "rate": 0.4090909090909091,
     "binom_p": 0.5234670639038086,
     "binom_p_greater": 0.8568606376647949,
     "perm_p_greater": 0.7908209179082092,
     "perm_p_two": 0.6251374862513749,
     "n_perm": 10000
    },
    "prompt_level": {
     "n_prompts": 7,
     "mean_rate": 0.42857142857142855,
     "n_above": 2,
     "n_below": 5,
     "n_half": 0,
     "sign_p": 0.453125
    },
    "kendall": {
     "n_prompts": 7,
     "mean": -0.11664236870396086,
     "median": -0.2357022603955159,
     "n_pos": 2,
     "n_neg": 5,
     "sign_p": 0.453125,
     "wilcoxon_p": 0.5625,
     "by_prompt": {
      "vp034": -0.2357022603955159,
      "vp052": -0.7071067811865477,
      "vp069": 0.7071067811865477,
      "vp189": -0.8164965809277261,
      "vp206": 0.7071067811865477,
      "vp258": -0.2357022603955159,
      "vp275": -0.2357022603955159
     }
    },
    "umag_matched": {
     "threshold": 0.4628031849861145,
     "n_candidates": 22,
     "n_pairs": 11,
     "n_valid": 11,
     "n_tie_vjs": 0,
     "n_tie_eval": 0,
     "agree": 6,
     "rate": 0.5454545454545454,
     "binom_p": 1.0,
     "binom_p_greater": 0.5
    },
    "top_bottom": {
     "n_prompts": 20,
     "n_valid": 4,
     "n_tie_eval": 16,
     "agree": 2,
     "rate": 0.5,
     "binom_p": 1.0,
     "binom_p_greater": 0.6875,
     "rows": [
      {
       "prompt_id": "vp000",
       "top": "vp000_s0",
       "bottom": "vp000_s1",
       "d_vjs": 417.9076232910156,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp017",
       "top": "vp017_s1",
       "bottom": "vp017_s3",
       "d_vjs": 220.673583984375,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp034",
       "top": "vp034_s0",
       "bottom": "vp034_s2",
       "d_vjs": 382.55859375,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp052",
       "top": "vp052_s0",
       "bottom": "vp052_s1",
       "d_vjs": 198.94583129882812,
       "d_ev": -1.0,
       "agree": false
      },
      {
       "prompt_id": "vp069",
       "top": "vp069_s0",
       "bottom": "vp069_s1",
       "d_vjs": 276.63592529296875,
       "d_ev": 1.0,
       "agree": true
      },
      {
       "prompt_id": "vp086",
       "top": "vp086_s1",
       "bottom": "vp086_s3",
       "d_vjs": 397.47418212890625,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp103",
       "top": "vp103_s3",
       "bottom": "vp103_s0",
       "d_vjs": 276.6538543701172,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp120",
       "top": "vp120_s1",
       "bottom": "vp120_s2",
       "d_vjs": 472.2169189453125,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp138",
       "top": "vp138_s0",
       "bottom": "vp138_s2",
       "d_vjs": 487.92535400390625,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp155",
       "top": "vp155_s0",
       "bottom": "vp155_s1",
       "d_vjs": 512.6058349609375,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp172",
       "top": "vp172_s3",
       "bottom": "vp172_s2",
       "d_vjs": 273.0596008300781,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp189",
       "top": "vp189_s3",
       "bottom": "vp189_s2",
       "d_vjs": 609.2134704589844,
       "d_ev": -1.0,
       "agree": false
      },
      {
       "prompt_id": "vp206",
       "top": "vp206_s3",
       "bottom": "vp206_s1",
       "d_vjs": 776.0985412597656,
       "d_ev": 1.0,
       "agree": true
      },
      {
       "prompt_id": "vp224",
       "top": "vp224_s3",
       "bottom": "vp224_s1",
       "d_vjs": 432.2232666015625,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp241",
       "top": "vp241_s3",
       "bottom": "vp241_s1",
       "d_vjs": 616.2715759277344,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp258",
       "top": "vp258_s3",
       "bottom": "vp258_s1",
       "d_vjs": 413.90411376953125,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp275",
       "top": "vp275_s0",
       "bottom": "vp275_s1",
       "d_vjs": 308.4659423828125,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp292",
       "top": "vp292_s2",
       "bottom": "vp292_s0",
       "d_vjs": 539.2642517089844,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp310",
       "top": "vp310_s3",
       "bottom": "vp310_s2",
       "d_vjs": 804.8256530761719,
       "d_ev": 0.0,
       "agree": null
      },
      {
       "prompt_id": "vp327",
       "top": "vp327_s3",
       "bottom": "vp327_s1",
       "d_vjs": 586.7523345947266,
       "d_ev": 0.0,
       "agree": null
      }
     ]
    }
   },
   "videophy_sa": {
    "all": {
     "n_pairs": 120,
     "n_valid": 117,
     "n_tie_vjs": 0,
     "n_tie_eval": 3,
     "agree": 67,
     "rate": 0.5726495726495726,
     "binom_p": 0.13875316894302603,
     "binom_p_greater": 0.06937658447151301,
     "perm_p_greater": 0.11188881111888811,
     "perm_p_two": 0.22757724227577242,
     "n_perm": 10000
    },
    "prompt_level": {
     "n_prompts": 20,
     "mean_rate": 0.5624999999999999,
     "n_above": 9,
     "n_below": 4,
     "n_half": 7,
     "sign_p": 0.266845703125
    },
    "kendall": {
     "n_prompts": 20,
     "mean": 0.13394403901804303,
     "median": 0.0,
     "n_pos": 9,
     "n_neg": 4,
     "sign_p": 0.266845703125,
     "wilcoxon_p": 0.237060546875,
     "by_prompt": {
      "vp000": 0.3333333333333334,
      "vp017": 0.6666666666666669,
      "vp034": 0.0,
      "vp052": 0.0,
      "vp069": -0.3333333333333334,
      "vp086": 0.3333333333333334,
      "vp103": 0.0,
      "vp120": 0.6666666666666669,
      "vp138": 0.0,
      "vp155": 0.3333333333333334,
      "vp172": 0.3333333333333334,
      "vp189": -0.3333333333333334,
      "vp206": 0.0,
      "vp224": -0.9128709291752769,
      "vp241": -0.4082482904638631,
      "vp258": 0.6666666666666669,
      "vp275": 0.3333333333333334,
      "vp292": 0.0,
      "vp310": 0.0,
      "vp327": 1.0
     }
    },
    "umag_matched": {
     "threshold": 0.5844113826751709,
     "n_candidates": 117,
     "n_pairs": 58,
     "n_valid": 58,
     "n_tie_vjs": 0,
     "n_tie_eval": 0,
     "agree": 33,
     "rate": 0.5689655172413793,
     "binom_p": 0.358143301806138,
     "binom_p_greater": 0.179071650903069
    },
    "top_bottom": {
     "n_prompts": 20,
     "n_valid": 20,
     "n_tie_eval": 0,
     "agree": 12,
     "rate": 0.6,
     "binom_p": 0.5034446716308594,
     "binom_p_greater": 0.2517223358154297,
     "rows": [
      {
       "prompt_id": "vp000",
       "top": "vp000_s0",
       "bottom": "vp000_s1",
       "d_vjs": 417.9076232910156,
       "d_ev": 3.2186508178710938e-06,
       "agree": true
      },
      {
       "prompt_id": "vp017",
       "top": "vp017_s1",
       "bottom": "vp017_s3",
       "d_vjs": 220.673583984375,
       "d_ev": 1.2814998626708984e-05,
       "agree": true
      },
      {
       "prompt_id": "vp034",
       "top": "vp034_s0",
       "bottom": "vp034_s2",
       "d_vjs": 382.55859375,
       "d_ev": -7.62939453125e-06,
       "agree": false
      },
      {
       "prompt_id": "vp052",
       "top": "vp052_s0",
       "bottom": "vp052_s1",
       "d_vjs": 198.94583129882812,
       "d_ev": -4.76837158203125e-06,
       "agree": false
      },
      {
       "prompt_id": "vp069",
       "top": "vp069_s0",
       "bottom": "vp069_s1",
       "d_vjs": 276.63592529296875,
       "d_ev": -8.296966552734375e-05,
       "agree": false
      },
      {
       "prompt_id": "vp086",
       "top": "vp086_s1",
       "bottom": "vp086_s3",
       "d_vjs": 397.47418212890625,
       "d_ev": 2.2649765014648438e-06,
       "agree": true
      },
      {
       "prompt_id": "vp103",
       "top": "vp103_s3",
       "bottom": "vp103_s0",
       "d_vjs": 276.6538543701172,
       "d_ev": 0.000202178955078125,
       "agree": true
      },
      {
       "prompt_id": "vp120",
       "top": "vp120_s1",
       "bottom": "vp120_s2",
       "d_vjs": 472.2169189453125,
       "d_ev": 3.921985626220703e-05,
       "agree": true
      },
      {
       "prompt_id": "vp138",
       "top": "vp138_s0",
       "bottom": "vp138_s2",
       "d_vjs": 487.92535400390625,
       "d_ev": -3.6954879760742188e-06,
       "agree": false
      },
      {
       "prompt_id": "vp155",
       "top": "vp155_s0",
       "bottom": "vp155_s1",
       "d_vjs": 512.6058349609375,
       "d_ev": 0.00028324127197265625,
       "agree": true
      },
      {
       "prompt_id": "vp172",
       "top": "vp172_s3",
       "bottom": "vp172_s2",
       "d_vjs": 273.0596008300781,
       "d_ev": 5.054473876953125e-05,
       "agree": true
      },
      {
       "prompt_id": "vp189",
       "top": "vp189_s3",
       "bottom": "vp189_s2",
       "d_vjs": 609.2134704589844,
       "d_ev": -1.9729137420654297e-05,
       "agree": false
      },
      {
       "prompt_id": "vp206",
       "top": "vp206_s3",
       "bottom": "vp206_s1",
       "d_vjs": 776.0985412597656,
       "d_ev": 3.0517578125e-05,
       "agree": true
      },
      {
       "prompt_id": "vp224",
       "top": "vp224_s3",
       "bottom": "vp224_s1",
       "d_vjs": 432.2232666015625,
       "d_ev": -6.818771362304688e-05,
       "agree": false
      },
      {
       "prompt_id": "vp241",
       "top": "vp241_s3",
       "bottom": "vp241_s1",
       "d_vjs": 616.2715759277344,
       "d_ev": -1.2278556823730469e-05,
       "agree": false
      },
      {
       "prompt_id": "vp258",
       "top": "vp258_s3",
       "bottom": "vp258_s1",
       "d_vjs": 413.90411376953125,
       "d_ev": 0.1185150146484375,
       "agree": true
      },
      {
       "prompt_id": "vp275",
       "top": "vp275_s0",
       "bottom": "vp275_s1",
       "d_vjs": 308.4659423828125,
       "d_ev": 2.6702880859375e-05,
       "agree": true
      },
      {
       "prompt_id": "vp292",
       "top": "vp292_s2",
       "bottom": "vp292_s0",
       "d_vjs": 539.2642517089844,
       "d_ev": -2.09808349609375e-05,
       "agree": false
      },
      {
       "prompt_id": "vp310",
       "top": "vp310_s3",
       "bottom": "vp310_s2",
       "d_vjs": 804.8256530761719,
       "d_ev": 8.106231689453125e-06,
       "agree": true
      },
      {
       "prompt_id": "vp327",
       "top": "vp327_s3",
       "bottom": "vp327_s1",
       "d_vjs": 586.7523345947266,
       "d_ev": 0.0010085105895996094,
       "agree": true
      }
     ]
    }
   },
   "u_mag": {
    "all": {
     "n_pairs": 120,
     "n_valid": 120,
     "n_tie_vjs": 0,
     "n_tie_eval": 0,
     "agree": 63,
     "rate": 0.525,
     "binom_p": 0.6482600518210047,
     "binom_p_greater": 0.32413002591050233,
     "perm_p_greater": 0.3541645835416458,
     "perm_p_two": 0.7079292070792921,
     "n_perm": 10000
    },
    "prompt_level": {
     "n_prompts": 20,
     "mean_rate": 0.5250000000000001,
     "n_above": 8,
     "n_below": 6,
     "n_half": 6,
     "sign_p": 0.79052734375
    },
    "kendall": {
     "n_prompts": 20,
     "mean": 0.05,
     "median": 0.0,
     "n_pos": 8,
     "n_neg": 6,
     "sign_p": 0.79052734375,
     "wilcoxon_p": 0.6556233105448941,
     "by_prompt": {
      "vp000": 0.3333333333333334,
      "vp017": -1.0,
      "vp034": 0.0,
      "vp052": -0.3333333333333334,
      "vp069": 0.0,
      "vp086": 0.6666666666666669,
      "vp103": 0.0,
      "vp120": 0.6666666666666669,
      "vp138": -0.6666666666666669,
      "vp155": -0.3333333333333334,
      "vp172": 0.6666666666666669,
      "vp189": 0.0,
      "vp206": 0.3333333333333334,
      "vp224": 0.0,
      "vp241": 0.6666666666666669,
      "vp258": 0.3333333333333334,
      "vp275": -0.3333333333333334,
      "vp292": 0.0,
      "vp310": 1.0,
      "vp327": -1.0
     }
    },
    "umag_matched": {
     "threshold": 0.5770400613546371,
     "n_candidates": 120,
     "n_pairs": 60,
     "n_valid": 60,
     "n_tie_vjs": 0,
     "n_tie_eval": 0,
     "agree": 30,
     "rate": 0.5,
     "binom_p": 1.0,
     "binom_p_greater": 0.5512890865042847
    },
    "top_bottom": {
     "n_prompts": 20,
     "n_valid": 20,
     "n_tie_eval": 0,
     "agree": 11,
     "rate": 0.55,
     "binom_p": 0.8238029479980469,
     "binom_p_greater": 0.41190147399902344,
     "rows": [
      {
       "prompt_id": "vp000",
       "top": "vp000_s0",
       "bottom": "vp000_s1",
       "d_vjs": 417.9076232910156,
       "d_ev": 1.0578814148902893,
       "agree": true
      },
      {
       "prompt_id": "vp017",
       "top": "vp017_s1",
       "bottom": "vp017_s3",
       "d_vjs": 220.673583984375,
       "d_ev": -2.4066725373268127,
       "agree": false
      },
      {
       "prompt_id": "vp034",
       "top": "vp034_s0",
       "bottom": "vp034_s2",
       "d_vjs": 382.55859375,
       "d_ev": -0.5844113826751709,
       "agree": false
      },
      {
       "prompt_id": "vp052",
       "top": "vp052_s0",
       "bottom": "vp052_s1",
       "d_vjs": 198.94583129882812,
       "d_ev": -0.9494926929473877,
       "agree": false
      },
      {
       "prompt_id": "vp069",
       "top": "vp069_s0",
       "bottom": "vp069_s1",
       "d_vjs": 276.63592529296875,
       "d_ev": -0.2169034481048584,
       "agree": false
      },
      {
       "prompt_id": "vp086",
       "top": "vp086_s1",
       "bottom": "vp086_s3",
       "d_vjs": 397.47418212890625,
       "d_ev": 2.113473892211914,
       "agree": true
      },
      {
       "prompt_id": "vp103",
       "top": "vp103_s3",
       "bottom": "vp103_s0",
       "d_vjs": 276.6538543701172,
       "d_ev": -0.9532895088195801,
       "agree": false
      },
      {
       "prompt_id": "vp120",
       "top": "vp120_s1",
       "bottom": "vp120_s2",
       "d_vjs": 472.2169189453125,
       "d_ev": 0.84501051902771,
       "agree": true
      },
      {
       "prompt_id": "vp138",
       "top": "vp138_s0",
       "bottom": "vp138_s2",
       "d_vjs": 487.92535400390625,
       "d_ev": -0.21662640571594238,
       "agree": false
      },
      {
       "prompt_id": "vp155",
       "top": "vp155_s0",
       "bottom": "vp155_s1",
       "d_vjs": 512.6058349609375,
       "d_ev": -0.022095441818237305,
       "agree": false
      },
      {
       "prompt_id": "vp172",
       "top": "vp172_s3",
       "bottom": "vp172_s2",
       "d_vjs": 273.0596008300781,
       "d_ev": 0.30145835876464844,
       "agree": true
      },
      {
       "prompt_id": "vp189",
       "top": "vp189_s3",
       "bottom": "vp189_s2",
       "d_vjs": 609.2134704589844,
       "d_ev": 0.22526156902313232,
       "agree": true
      },
      {
       "prompt_id": "vp206",
       "top": "vp206_s3",
       "bottom": "vp206_s1",
       "d_vjs": 776.0985412597656,
       "d_ev": 0.08163213729858398,
       "agree": true
      },
      {
       "prompt_id": "vp224",
       "top": "vp224_s3",
       "bottom": "vp224_s1",
       "d_vjs": 432.2232666015625,
       "d_ev": 1.032121181488037,
       "agree": true
      },
      {
       "prompt_id": "vp241",
       "top": "vp241_s3",
       "bottom": "vp241_s1",
       "d_vjs": 616.2715759277344,
       "d_ev": 1.4990342855453491,
       "agree": true
      },
      {
       "prompt_id": "vp258",
       "top": "vp258_s3",
       "bottom": "vp258_s1",
       "d_vjs": 413.90411376953125,
       "d_ev": 0.7325050830841064,
       "agree": true
      },
      {
       "prompt_id": "vp275",
       "top": "vp275_s0",
       "bottom": "vp275_s1",
       "d_vjs": 308.4659423828125,
       "d_ev": -0.7607536315917969,
       "agree": false
      },
      {
       "prompt_id": "vp292",
       "top": "vp292_s2",
       "bottom": "vp292_s0",
       "d_vjs": 539.2642517089844,
       "d_ev": 0.10705482959747314,
       "agree": true
      },
      {
       "prompt_id": "vp310",
       "top": "vp310_s3",
       "bottom": "vp310_s2",
       "d_vjs": 804.8256530761719,
       "d_ev": 0.6489906013011932,
       "agree": true
      },
      {
       "prompt_id": "vp327",
       "top": "vp327_s3",
       "bottom": "vp327_s1",
       "d_vjs": 586.7523345947266,
       "d_ev": -0.6684190034866333,
       "agree": false
      }
     ]
    }
   }
  },
  "note_u_mag": "evaluators.u_mag = VJS 방향과 움직임 크기 방향의 일치 (VJS 가 움직임을 따르는지 보는 진단, 판정에 안 씀)"
 },
 "part2": {
  "definition": "type 마다 같은 원본 영상의 (원본 − 위반): VJS 는 원본이 더 높은 비율 (가설: > 0.5), VideoPhy PC 도 같은 꼴. 동점은 '높지 않음', 부호 검정은 동점 뺌. 원본 = Part 1 의 같은 영상 (VJS·PC 그대로)",
  "types": {
   "reverse": {
    "vjs": {
     "n": 5,
     "n_orig_higher": 1,
     "n_viol_higher": 4,
     "n_tie": 0,
     "rate_orig_higher": 0.2,
     "sign_p": 0.375,
     "mean_diff": -45.93480682373047,
     "median_diff": -20.81378936767578
    },
    "videophy_pc": {
     "n": 5,
     "n_orig_higher": 3,
     "n_viol_higher": 2,
     "n_tie": 0,
     "rate_orig_higher": 0.6,
     "sign_p": 1.0,
     "mean_diff": 0.009765625,
     "median_diff": 0.0244140625
    }
   },
   "freeze": {
    "vjs": {
     "n": 5,
     "n_orig_higher": 1,
     "n_viol_higher": 4,
     "n_tie": 0,
     "rate_orig_higher": 0.2,
     "sign_p": 0.375,
     "mean_diff": -84.62778930664062,
     "median_diff": -103.994140625
    },
    "videophy_pc": {
     "n": 5,
     "n_orig_higher": 3,
     "n_viol_higher": 1,
     "n_tie": 1,
     "rate_orig_higher": 0.6,
     "sign_p": 0.625,
     "mean_diff": 0.003515625,
     "median_diff": 0.015625
    }
   },
   "teleport": {
    "vjs": {
     "n": 5,
     "n_orig_higher": 1,
     "n_viol_higher": 4,
     "n_tie": 0,
     "rate_orig_higher": 0.2,
     "sign_p": 0.375,
     "mean_diff": -195.6883514404297,
     "median_diff": -203.71829223632812
    },
    "videophy_pc": {
     "n": 5,
     "n_orig_higher": 2,
     "n_viol_higher": 2,
     "n_tie": 1,
     "rate_orig_higher": 0.4,
     "sign_p": 1.0,
     "mean_diff": 0.0009765625,
     "median_diff": 0.0
    }
   },
   "vanish": {
    "vjs": {
     "n": 5,
     "n_orig_higher": 0,
     "n_viol_higher": 5,
     "n_tie": 0,
     "rate_orig_higher": 0.0,
     "sign_p": 0.0625,
     "mean_diff": -117.6639419555664,
     "median_diff": -126.05474853515625
    },
    "videophy_pc": {
     "n": 5,
     "n_orig_higher": 4,
     "n_viol_higher": 1,
     "n_tie": 0,
     "rate_orig_higher": 0.8,
     "sign_p": 0.375,
     "mean_diff": 0.0384765625,
     "median_diff": 0.046875
    }
   }
  }
 }
}
- GPU-h: 1.68
- 결과: `workdir/online/physical_aware/B11/eval/B11.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-17T01:21:50Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 판단 불가)
- 값: null
- GPU-h: 2.54
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-17T04:00:34Z — 아니오
- 결론: aprx_vjs_loss − base (PC·SA 공통 짝 16; PC 짝 16, SA 짝 16): PC 원점수 차 -0.054 (p 0.302, u_mag 보정 0.00175 p 0.979), SA 원점수 차 -0.0604 (p 0.18) — 모든 판정 arm 이 videorepa 를 못 이김: aprx_vjs_loss (못 미침: pc_up, pc_sig, sa_not_down); vjs_rw (못 미침: pc_up, pc_sig); vjs_rw_contrastive (못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up); vjs_draft (못 미침: pc_up, sa_not_down, pc_adj_up) | baseline: SA raw 9.73e-05 (≥0.5 0) PC raw 0.296 (≥0.5 0.0625) VP2 PC 5 VJS -390 u_mag 2.24; base: SA raw 0.302 (≥0.5 0.25) PC raw 0.426 (≥0.5 0.438) VP2 PC 4.31 VJS 544 u_mag 1.64; videorepa: SA raw 0.22 (≥0.5 0.25) PC raw 0.427 (≥0.5 0.375) VP2 PC 4.44 VJS 516 u_mag 1.74; aprx_vjs_loss: SA raw 0.159 (≥0.5 0.125) PC raw 0.373 (≥0.5 0.438) VP2 PC 4.31 VJS 476 u_mag 2.03; vjs_rw: SA raw 0.295 (≥0.5 0.375) PC raw 0.452 (≥0.5 0.438) VP2 PC 4.5 VJS 544 u_mag 1.57; vjs_rw_contrastive: SA raw 0.209 (≥0.5 0.188) PC raw 0.396 (≥0.5 0.438) VP2 PC 4.38 VJS 538 u_mag 1.85; vjs_draft: SA raw 0.000233 (≥0.5 0) PC raw 0.265 (≥0.5 0) VP2 PC 5 VJS -401 u_mag 2.53
- 판정 기준: 예 = aprx_vjs_loss − base 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 판단 불가)
- 값: {
 "arms": {
  "baseline": {
   "n_videos": 16,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0625,
   "videophy_SA_raw_mean": 9.726360440254211e-05,
   "videophy_PC_raw_mean": 0.29571533203125,
   "videophy_n": 16,
   "videophy2_SA_mean": 2.0625,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 16,
   "vjs_mean": -389.57510471343994,
   "u_mag_mean": 2.2422540858387947,
   "lpmc_trans_mean": 0.03165680044912733,
   "pgml_trans_mean": 0.07166392356157303,
   "clip_temp_mean": 0.9956806413829327,
   "clip_text_mean": 0.2099041659384966
  },
  "base": {
   "n_videos": 16,
   "videophy_SA": 0.25,
   "videophy_PC": 0.4375,
   "videophy_SA_raw_mean": 0.3021870292723179,
   "videophy_PC_raw_mean": 0.42606353759765625,
   "videophy_n": 16,
   "videophy2_SA_mean": 3.6875,
   "videophy2_PC_mean": 4.3125,
   "videophy2_SA_ge4": 0.625,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.625,
   "videophy2_n": 16,
   "vjs_mean": 544.1799178123474,
   "u_mag_mean": 1.6409911885857582,
   "lpmc_trans_mean": 0.018658397952094674,
   "pgml_trans_mean": 0.0564872941467911,
   "clip_temp_mean": 0.9987702742218971,
   "clip_text_mean": 0.2146054795011878
  },
  "videorepa": {
   "n_videos": 16,
   "videophy_SA": 0.25,
   "videophy_PC": 0.375,
   "videophy_SA_raw_mean": 0.219584658741951,
   "videophy_PC_raw_mean": 0.4266242980957031,
   "videophy_n": 16,
   "videophy2_SA_mean": 3.5,
   "videophy2_PC_mean": 4.4375,
   "videophy2_SA_ge4": 0.5,
   "videophy2_PC_ge4": 0.9375,
   "videophy2_both_ge4": 0.5,
   "videophy2_n": 16,
   "vjs_mean": 516.2028651237488,
   "u_mag_mean": 1.7378815915435553,
   "lpmc_trans_mean": 0.022919108661881182,
   "pgml_trans_mean": 0.061524164164438844,
   "clip_temp_mean": 0.9984640963375568,
   "clip_text_mean": 0.211672343313694
  },
  "aprx_vjs_loss": {
   "n_videos": 16,
   "videophy_SA": 0.125,
   "videophy_PC": 0.4375,
   "videophy_SA_raw_mean": 0.15922145172953606,
   "videophy_PC_raw_mean": 0.37261962890625,
   "videophy_n": 16,
   "videophy2_SA_mean": 3.4375,
   "videophy2_PC_mean": 4.3125,
   "videophy2_SA_ge4": 0.5,
   "videophy2_PC_ge4": 0.875,
   "videophy2_both_ge4": 0.5,
   "videophy2_n": 16,
   "vjs_mean": 475.9619483947754,
   "u_mag_mean": 2.0305113531649113,
   "lpmc_trans_mean": 0.021613704462652095,
   "pgml_trans_mean": 0.058308065170422196,
   "clip_temp_mean": 0.9984083436429501,
   "clip_text_mean": 0.21272835414856672
  },
  "vjs_rw": {
   "n_videos": 16,
   "videophy_SA": 0.375,
   "videophy_PC": 0.4375,
   "videophy_SA_raw_mean": 0.2947172299027443,
   "videophy_PC_raw_mean": 0.4517822265625,
   "videophy_n": 16,
   "videophy2_SA_mean": 3.375,
   "videophy2_PC_mean": 4.5,
   "videophy2_SA_ge4": 0.4375,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.4375,
   "videophy2_n": 16,
   "vjs_mean": 543.8038272857666,
   "u_mag_mean": 1.5667760465294123,
   "lpmc_trans_mean": 0.01707850479579065,
   "pgml_trans_mean": 0.05839656596072018,
   "clip_temp_mean": 0.9982990100979805,
   "clip_text_mean": 0.212683348916471
  },
  "vjs_rw_contrastive": {
   "n_videos": 16,
   "videophy_SA": 0.1875,
   "videophy_PC": 0.4375,
   "videophy_SA_raw_mean": 0.20859653875231743,
   "videophy_PC_raw_mean": 0.39642333984375,
   "videophy_n": 16,
   "videophy2_SA_mean": 3.375,
   "videophy2_PC_mean": 4.375,
   "videophy2_SA_ge4": 0.4375,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.4375,
   "videophy2_n": 16,
   "vjs_mean": 537.8698377609253,
   "u_mag_mean": 1.8520649448037148,
   "lpmc_trans_mean": 0.01655759909772314,
   "pgml_trans_mean": 0.059735524002462626,
   "clip_temp_mean": 0.9982362389564514,
   "clip_text_mean": 0.21299235615879297
  },
  "vjs_draft": {
   "n_videos": 16,
   "videophy_SA": 0.0,
   "videophy_PC": 0.0,
   "videophy_SA_raw_mean": 0.0002325698733329773,
   "videophy_PC_raw_mean": 0.265350341796875,
   "videophy_n": 16,
   "videophy2_SA_mean": 2.0625,
   "videophy2_PC_mean": 5.0,
   "videophy2_SA_ge4": 0.0,
   "videophy2_PC_ge4": 1.0,
   "videophy2_both_ge4": 0.0,
   "videophy2_n": 16,
   "vjs_mean": -400.81111335754395,
   "u_mag_mean": 2.5264623910188675,
   "lpmc_trans_mean": 0.03709617105778307,
   "pgml_trans_mean": 0.0765161975286901,
   "clip_temp_mean": 0.9949040599167347,
   "clip_text_mean": 0.20922940596938133
  }
 },
 "refs": [
  "videorepa",
  "base",
  "baseline"
 ],
 "comparisons": [
  {
   "arm": "aprx_vjs_loss",
   "ref": "videorepa",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.15922145172953606,
     "mean_diff": -0.06036320701241493,
     "median_diff": -1.8030405044555664e-05,
     "sd_diff": 0.3257815860062224,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.2957763671875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.056138066049093195,
      "slope": -0.014438521016836276,
      "p": 0.5599558642519911
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.37261962890625,
     "mean_diff": -0.054004669189453125,
     "median_diff": -0.087890625,
     "sd_diff": 0.25055188142467905,
     "n_up": 5,
     "n_down": 10,
     "n_better": 5,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.5614013671875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.001752117227025729,
      "slope": -0.19053696420880298,
      "p": 0.9785599341377849
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.5,
     "mean_lora": 3.4375,
     "mean_diff": -0.0625,
     "median_diff": 0.0,
     "sd_diff": 0.5737304826019501,
     "n_up": 2,
     "n_down": 3,
     "n_better": 2,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.21711511743117004,
      "slope": 0.5283642940981239,
      "p": 0.13507326298485642
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.4375,
     "mean_lora": 4.3125,
     "mean_diff": -0.125,
     "median_diff": 0.0,
     "sd_diff": 0.806225774829855,
     "n_up": 4,
     "n_down": 6,
     "n_better": 4,
     "sign_p": 0.75390625,
     "wilcoxon_p": 0.75390625,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.026641809686276913,
      "slope": -0.5182036469772736,
      "p": 0.9027086829500336
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 516.2028651237488,
     "mean_lora": 475.9619483947754,
     "mean_diff": -40.24091672897339,
     "median_diff": 7.008697509765625,
     "sd_diff": 234.60293871622267,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.899932861328125,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -30.884649948475953,
      "slope": -31.97305266784122,
      "p": 0.654251779897146
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.7378815915435553,
     "mean_lora": 2.0305113531649113,
     "mean_diff": 0.292629761621356,
     "median_diff": 0.11132937669754028,
     "sd_diff": 0.6111878031943734,
     "n_up": 10,
     "n_down": 6,
     "n_better": null,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.17535400390625,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.022919108661881182,
     "mean_lora": 0.021613704462652095,
     "mean_diff": -0.0013054041992290877,
     "median_diff": -0.001074677100405097,
     "sd_diff": 0.012295213125746664,
     "n_up": 7,
     "n_down": 9,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.596588134765625,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.006101477151236604,
      "slope": 0.016389559713387337,
      "p": 0.010247357362814121
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.061524164164438844,
     "mean_lora": 0.058308065170422196,
     "mean_diff": -0.0032160989940166473,
     "median_diff": 5.8317556977272034e-05,
     "sd_diff": 0.010218261723920014,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.5618896484375,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.004818388340575951,
      "slope": 0.005475483210188862,
      "p": 0.10582723579964706
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9984640963375568,
     "mean_lora": 0.9984083436429501,
     "mean_diff": -5.5752694606781006e-05,
     "median_diff": -4.4673681259155273e-05,
     "sd_diff": 0.0009686950069118674,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.820892333984375,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.00013248759443141344,
      "slope": -0.0006432711696692192,
      "p": 0.6122862231631885
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.211672343313694,
     "mean_lora": 0.21272835414856672,
     "mean_diff": 0.0010560108348727226,
     "median_diff": 0.0019850358366966248,
     "sd_diff": 0.007819919433578583,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.49542236328125,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0006574942461318578,
      "slope": 0.0013618457211352257,
      "p": 0.7738840760872264
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.37261962890625,
     "mean_diff": -0.054004669189453125,
     "median_diff": -0.087890625,
     "sd_diff": 0.25055188142467905,
     "n_up": 5,
     "n_down": 10,
     "n_better": 5,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.5614013671875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.15922145172953606,
     "mean_diff": -0.06036320701241493,
     "median_diff": -1.8030405044555664e-05,
     "sd_diff": 0.3257815860062224,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.2957763671875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.001752117227025729,
     "slope": -0.19053696420880298,
     "p": 0.9785599341377849
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": [
    "LPMC translation"
   ]
  },
  {
   "arm": "vjs_rw",
   "ref": "videorepa",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.2947172299027443,
     "mean_diff": 0.0751325711607933,
     "median_diff": 6.854534149169922e-06,
     "sd_diff": 0.3028202430004208,
     "n_up": 9,
     "n_down": 5,
     "n_better": 9,
     "sign_p": 0.4239501953125,
     "wilcoxon_p": 0.34912109375,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.06346540337304198,
      "slope": -0.06818696487473248,
      "p": 0.4386453002044587
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.025157928466796875,
     "median_diff": -0.015625,
     "sd_diff": 0.16152109580128027,
     "n_up": 7,
     "n_down": 8,
     "n_better": 7,
     "sign_p": 1.0,
     "wilcoxon_p": 0.6097412109375,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.034813565113375335,
      "slope": 0.05643088098506895,
      "p": 0.4172296957609767
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.5,
     "mean_lora": 3.375,
     "mean_diff": -0.125,
     "median_diff": 0.0,
     "sd_diff": 0.6191391873668903,
     "n_up": 1,
     "n_down": 2,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 0.75,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.032382353750895404,
      "slope": 0.5412895662817306,
      "p": 0.80402327658722
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.4375,
     "mean_lora": 4.5,
     "mean_diff": 0.0625,
     "median_diff": 0.0,
     "sd_diff": 0.5737304826019501,
     "n_up": 3,
     "n_down": 2,
     "n_better": 3,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.05528008911991369,
      "slope": -0.04219565695249409,
      "p": 0.7226490342330221
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 516.2028651237488,
     "mean_lora": 543.8038272857666,
     "mean_diff": 27.600962162017822,
     "median_diff": 24.688018798828125,
     "sd_diff": 94.58109640970308,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.274444580078125,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 16.32681976664762,
      "slope": -65.88998851228533,
      "p": 0.46606671957238355
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.7378815915435553,
     "mean_lora": 1.5667760465294123,
     "mean_diff": -0.171105545014143,
     "median_diff": -0.05960521101951599,
     "sd_diff": 0.7211219584070074,
     "n_up": 6,
     "n_down": 10,
     "n_better": null,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.596588134765625,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.022919108661881182,
     "mean_lora": 0.01707850479579065,
     "mean_diff": -0.005840603866090532,
     "median_diff": -0.0011739199981093407,
     "sd_diff": 0.0194203430040429,
     "n_up": 7,
     "n_down": 9,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.40374755859375,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0020056117996999157,
      "slope": 0.02241302037332355,
      "p": 0.495903858841802
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.061524164164438844,
     "mean_lora": 0.05839656596072018,
     "mean_diff": -0.0031275982037186623,
     "median_diff": -0.0013163089752197266,
     "sd_diff": 0.006825008591583615,
     "n_up": 6,
     "n_down": 10,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.21142578125,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.00248828259784816,
      "slope": 0.0037363815755804917,
      "p": 0.15857067039162687
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9984640963375568,
     "mean_lora": 0.9982990100979805,
     "mean_diff": -0.00016508623957633972,
     "median_diff": -0.00023856759071350098,
     "sd_diff": 0.0005228077929564383,
     "n_up": 6,
     "n_down": 10,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.21142578125,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.00025032706169247877,
      "slope": -0.0004981768539943773,
      "p": 0.02679641458512349
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.211672343313694,
     "mean_lora": 0.212683348916471,
     "mean_diff": 0.0010110056027770042,
     "median_diff": 0.00010602176189422607,
     "sd_diff": 0.008620412439855174,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.93988037109375,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0008987577788276001,
      "slope": -0.000656015115934005,
      "p": 0.7010271784800839
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.025157928466796875,
     "median_diff": -0.015625,
     "sd_diff": 0.16152109580128027,
     "n_up": 7,
     "n_down": 8,
     "n_better": 7,
     "sign_p": 1.0,
     "wilcoxon_p": 0.6097412109375
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.2947172299027443,
     "mean_diff": 0.0751325711607933,
     "median_diff": 6.854534149169922e-06,
     "sd_diff": 0.3028202430004208,
     "n_up": 9,
     "n_down": 5,
     "n_better": 9,
     "sign_p": 0.4239501953125,
     "wilcoxon_p": 0.34912109375
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.034813565113375335,
     "slope": 0.05643088098506895,
     "p": 0.4172296957609767
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": [
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_rw_contrastive",
   "ref": "videorepa",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.20859653875231743,
     "mean_diff": -0.01098811998963356,
     "median_diff": -9.357929229736328e-06,
     "sd_diff": 0.29371766891274137,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.781951904296875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0060516749184582365,
      "slope": -0.14923186630600793,
      "p": 0.9343477140830475
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.39642333984375,
     "mean_diff": -0.030200958251953125,
     "median_diff": -0.07421875,
     "sd_diff": 0.18911525476169366,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.596588134765625,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.022390223282032794,
      "slope": -0.06840519871687487,
      "p": 0.6484293969899322
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.5,
     "mean_lora": 3.375,
     "mean_diff": -0.125,
     "median_diff": 0.0,
     "sd_diff": 0.7187952884282609,
     "n_up": 2,
     "n_down": 3,
     "n_better": 2,
     "sign_p": 1.0,
     "wilcoxon_p": 0.75,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.13588579548324792,
      "slope": 0.09533609911109653,
      "p": 0.481425929142408
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.4375,
     "mean_lora": 4.375,
     "mean_diff": -0.0625,
     "median_diff": 0.0,
     "sd_diff": 0.5737304826019501,
     "n_up": 2,
     "n_down": 3,
     "n_better": 2,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0415389192079891,
      "slope": -0.1835738765199198,
      "p": 0.7814132824453042
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 516.2028651237488,
     "mean_lora": 537.8698377609253,
     "mean_diff": 21.666972637176514,
     "median_diff": -11.1005859375,
     "sd_diff": 261.4952030846164,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.899932861328125,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 18.840874018065794,
      "slope": 24.75053095236776,
      "p": 0.7872722091436313
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.7378815915435553,
     "mean_lora": 1.8520649448037148,
     "mean_diff": 0.11418335326015949,
     "median_diff": 0.12469986081123352,
     "sd_diff": 0.6933493043173474,
     "n_up": 10,
     "n_down": 6,
     "n_better": null,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.375457763671875,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.022919108661881182,
     "mean_lora": 0.01655759909772314,
     "mean_diff": -0.006361509564158041,
     "median_diff": -0.0015808199532330036,
     "sd_diff": 0.01497541950505804,
     "n_up": 6,
     "n_down": 10,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.252227783203125,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.008399925506172736,
      "slope": 0.017852128912086634,
      "p": 0.0019649207751764523
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.061524164164438844,
     "mean_lora": 0.059735524002462626,
     "mean_diff": -0.0017886401619762182,
     "median_diff": -0.0009073279798030853,
     "sd_diff": 0.009343707527305695,
     "n_up": 7,
     "n_down": 9,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.49542236328125,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0025581999557514083,
      "slope": 0.0067396846545730435,
      "p": 0.24836717098473532
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9984640963375568,
     "mean_lora": 0.9982362389564514,
     "mean_diff": -0.00022785738110542297,
     "median_diff": -0.0002746284008026123,
     "sd_diff": 0.0010448807109487486,
     "n_up": 5,
     "n_down": 11,
     "n_better": 5,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.2978515625,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0001472330208919934,
      "slope": -0.0007060955727034228,
      "p": 0.5531553945076417
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.211672343313694,
     "mean_lora": 0.21299235615879297,
     "mean_diff": 0.0013200128450989723,
     "median_diff": 0.002738557755947113,
     "sd_diff": 0.007754852622697409,
     "n_up": 10,
     "n_down": 6,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.5618896484375,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0012152130669293552,
      "slope": 0.0009178201128043371,
      "p": 0.5587372010813827
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.39642333984375,
     "mean_diff": -0.030200958251953125,
     "median_diff": -0.07421875,
     "sd_diff": 0.18911525476169366,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.596588134765625
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.20859653875231743,
     "mean_diff": -0.01098811998963356,
     "median_diff": -9.357929229736328e-06,
     "sd_diff": 0.29371766891274137,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.781951904296875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.022390223282032794,
     "slope": -0.06840519871687487,
     "p": 0.6484293969899322
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": [
    "LPMC translation"
   ]
  },
  {
   "arm": "vjs_draft",
   "ref": "videorepa",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": -0.219352088868618,
     "median_diff": -0.04024505615234375,
     "sd_diff": 0.3251639120487842,
     "n_up": 3,
     "n_down": 13,
     "n_better": 3,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.000762939453125,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.22322039044625097,
      "slope": 0.004905396606418482,
      "p": 0.07777048333843856
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.16127395629882812,
     "median_diff": -0.171142578125,
     "sd_diff": 0.2214781459431959,
     "n_up": 1,
     "n_down": 14,
     "n_better": 1,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0040283203125,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.23073777320567146,
      "slope": 0.08808712683983884,
      "p": 0.008419066609371757
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.5,
     "mean_lora": 2.0625,
     "mean_diff": -1.4375,
     "median_diff": -1.5,
     "sd_diff": 1.2093386622447824,
     "n_up": 0,
     "n_down": 11,
     "n_better": 0,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0009765625,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -1.7649244967494278,
      "slope": 0.4152072900675263,
      "p": 0.0008486325689289359
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.4375,
     "mean_lora": 5.0,
     "mean_diff": 0.5625,
     "median_diff": 0.5,
     "sd_diff": 0.6291528696058958,
     "n_up": 8,
     "n_down": 0,
     "n_better": 8,
     "sign_p": 0.0078125,
     "wilcoxon_p": 0.0078125,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.5406416728645673,
      "slope": 0.02771856371595176,
      "p": 0.031836008366844325
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 516.2028651237488,
     "mean_lora": -400.81111335754395,
     "mean_diff": -917.0139784812927,
     "median_diff": -892.3748664855957,
     "sd_diff": 332.82820415090856,
     "n_up": 0,
     "n_down": 16,
     "n_better": 0,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -1035.5849831353185,
      "slope": 150.35999447731646,
      "p": 2.216551279394655e-07
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.7378815915435553,
     "mean_lora": 2.5264623910188675,
     "mean_diff": 0.7885807994753122,
     "median_diff": 1.000289499759674,
     "sd_diff": 0.8386671314320839,
     "n_up": 13,
     "n_down": 3,
     "n_better": null,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.004180908203125,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.022919108661881182,
     "mean_lora": 0.03709617105778307,
     "mean_diff": 0.014177062395901885,
     "median_diff": 0.014324394753202796,
     "sd_diff": 0.018877890040444156,
     "n_up": 14,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00628662109375,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0032025876126402127,
      "slope": 0.013916741049951527,
      "p": 0.5591447906538085
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.061524164164438844,
     "mean_lora": 0.0765161975286901,
     "mean_diff": 0.014992033364251256,
     "median_diff": 0.010655911639332771,
     "sd_diff": 0.014209873095057729,
     "n_up": 14,
     "n_down": 2,
     "n_better": 2,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00030517578125,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.008617794569611474,
      "slope": 0.008083177778207289,
      "p": 0.07642197286150121
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9984640963375568,
     "mean_lora": 0.9949040599167347,
     "mean_diff": -0.0035600364208221436,
     "median_diff": -0.003266960382461548,
     "sd_diff": 0.002122653578827845,
     "n_up": 1,
     "n_down": 15,
     "n_better": 1,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 6.103515625e-05,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.002842899847858257,
      "slope": -0.0009094015140123096,
      "p": 0.001372398793494461
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.211672343313694,
     "mean_lora": 0.20922940596938133,
     "mean_diff": -0.002442937344312668,
     "median_diff": -0.0036972835659980774,
     "sd_diff": 0.009768786150318363,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.2978515625,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0003452649274904153,
      "slope": -0.003535721734105412,
      "p": 0.9195530776171037
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.4266242980957031,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.16127395629882812,
     "median_diff": -0.171142578125,
     "sd_diff": 0.2214781459431959,
     "n_up": 1,
     "n_down": 14,
     "n_better": 1,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0040283203125
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.219584658741951,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": -0.219352088868618,
     "median_diff": -0.04024505615234375,
     "sd_diff": 0.3251639120487842,
     "n_up": 3,
     "n_down": 13,
     "n_better": 3,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.000762939453125
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.23073777320567146,
     "slope": 0.08808712683983884,
     "p": 0.008419066609371757
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy PC (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "Motion magnitude",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy PC (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "videorepa",
   "ref": "base",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.219584658741951,
     "mean_diff": -0.0826023705303669,
     "median_diff": -0.016019821166992188,
     "sd_diff": 0.27684057804538625,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.172607421875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.046104785324716575,
      "slope": -0.3766893736787092,
      "p": 0.40874628314030237
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.4266242980957031,
     "mean_diff": 0.000560760498046875,
     "median_diff": -0.022369384765625,
     "sd_diff": 0.17700115786845136,
     "n_up": 6,
     "n_down": 9,
     "n_better": 6,
     "sign_p": 0.60723876953125,
     "wilcoxon_p": 0.9669189453125,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.011198918393686875,
      "slope": -0.10979578545331993,
      "p": 0.8049075808224974
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.6875,
     "mean_lora": 3.5,
     "mean_diff": -0.1875,
     "median_diff": 0.0,
     "sd_diff": 0.6551081335677849,
     "n_up": 1,
     "n_down": 3,
     "n_better": 1,
     "sign_p": 0.625,
     "wilcoxon_p": 0.5,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.17268060305977845,
      "slope": -0.1529501012259852,
      "p": 0.3319415024215888
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.3125,
     "mean_lora": 4.4375,
     "mean_diff": 0.125,
     "median_diff": 0.0,
     "sd_diff": 0.6191391873668903,
     "n_up": 4,
     "n_down": 2,
     "n_better": 4,
     "sign_p": 0.6875,
     "wilcoxon_p": 0.6875,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.16738238870546449,
      "slope": -0.437426075355731,
      "p": 0.2930330851437374
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 544.1799178123474,
     "mean_lora": 516.2028651237488,
     "mean_diff": -27.977052688598633,
     "median_diff": -47.084922790527344,
     "sd_diff": 149.5890393800316,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.49542236328125,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -29.06938212130611,
      "slope": 11.273866134949062,
      "p": 0.47358427307342776
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.6409911885857582,
     "mean_lora": 1.7378815915435553,
     "mean_diff": 0.09689040295779705,
     "median_diff": -0.02795293927192688,
     "sd_diff": 0.493811129329653,
     "n_up": 8,
     "n_down": 8,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.018658397952094674,
     "mean_lora": 0.022919108661881182,
     "mean_diff": 0.004260710709786508,
     "median_diff": 0.00020437390776351094,
     "sd_diff": 0.012455025773594098,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.596588134765625,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.002202130155784104,
      "slope": 0.02124648562870637,
      "p": 0.23442637516950277
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.0564872941467911,
     "mean_lora": 0.061524164164438844,
     "mean_diff": 0.005036870017647743,
     "median_diff": 0.0014405082911252975,
     "sd_diff": 0.01078107748859505,
     "n_up": 12,
     "n_down": 4,
     "n_better": 4,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.03863525390625,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.004364053274927994,
      "slope": 0.006944100986067844,
      "p": 0.12816663793499855
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9987702742218971,
     "mean_lora": 0.9984640963375568,
     "mean_diff": -0.00030617788434028625,
     "median_diff": -3.403425216674805e-05,
     "sd_diff": 0.0008218544903829644,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.348388671875,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0002247125212962103,
      "slope": -0.000840799094205028,
      "p": 0.2500767704482648
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2146054795011878,
     "mean_lora": 0.211672343313694,
     "mean_diff": -0.002933136187493801,
     "median_diff": -0.002525925636291504,
     "sd_diff": 0.00652131005389498,
     "n_up": 6,
     "n_down": 10,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.083251953125,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.003097661780798611,
      "slope": 0.001698058716676746,
      "p": 0.09114816733005537
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.4266242980957031,
     "mean_diff": 0.000560760498046875,
     "median_diff": -0.022369384765625,
     "sd_diff": 0.17700115786845136,
     "n_up": 6,
     "n_down": 9,
     "n_better": 6,
     "sign_p": 0.60723876953125,
     "wilcoxon_p": 0.9669189453125
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.219584658741951,
     "mean_diff": -0.0826023705303669,
     "median_diff": -0.016019821166992188,
     "sd_diff": 0.27684057804538625,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.172607421875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.011198918393686875,
     "slope": -0.10979578545331993,
     "p": 0.8049075808224974
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "base",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.15922145172953606,
     "mean_diff": -0.14296557754278183,
     "median_diff": -0.009774327278137207,
     "sd_diff": 0.28052182209752863,
     "n_up": 3,
     "n_down": 10,
     "n_better": 3,
     "sign_p": 0.09228515625,
     "wilcoxon_p": 0.039794921875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.15001088335364612,
      "slope": 0.018087140157368235,
      "p": 0.09422929516493346
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.37261962890625,
     "mean_diff": -0.05344390869140625,
     "median_diff": -0.04833984375,
     "sd_diff": 0.18475712450163828,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.280059814453125,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.014928702047425385,
      "slope": -0.09887859511867278,
      "p": 0.7742347223119997
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.6875,
     "mean_lora": 3.4375,
     "mean_diff": -0.25,
     "median_diff": 0.0,
     "sd_diff": 0.8563488385776752,
     "n_up": 3,
     "n_down": 6,
     "n_better": 3,
     "sign_p": 0.5078125,
     "wilcoxon_p": 0.3984375,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.45203617970184073,
      "slope": 0.5186796424778817,
      "p": 0.0706840260495658
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.3125,
     "mean_lora": 4.3125,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.6324555320336759,
     "n_up": 3,
     "n_down": 3,
     "n_better": 3,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.07840286099132854,
      "slope": -0.20128062195711194,
      "p": 0.6762016149367519
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 544.1799178123474,
     "mean_lora": 475.9619483947754,
     "mean_diff": -68.21796941757202,
     "median_diff": -12.506927490234375,
     "sd_diff": 182.79164603912497,
     "n_up": 6,
     "n_down": 10,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.252227783203125,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -57.2255429189588,
      "slope": -28.220429898641328,
      "p": 0.3087911571965839
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.6409911885857582,
     "mean_lora": 2.0305113531649113,
     "mean_diff": 0.38952016457915306,
     "median_diff": 0.1339184045791626,
     "sd_diff": 0.7026749342485709,
     "n_up": 12,
     "n_down": 4,
     "n_better": null,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.033538818359375,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.018658397952094674,
     "mean_lora": 0.021613704462652095,
     "mean_diff": 0.0029553065105574206,
     "median_diff": -0.0024742557434365153,
     "sd_diff": 0.012792587198539299,
     "n_up": 7,
     "n_down": 9,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.4637451171875,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0028010182630230293,
      "slope": 0.014777989169828271,
      "p": 0.22921876796326884
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.0564872941467911,
     "mean_lora": 0.058308065170422196,
     "mean_diff": 0.0018207710236310959,
     "median_diff": 0.0016061272472143173,
     "sd_diff": 0.005859287660705962,
     "n_up": 10,
     "n_down": 6,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.252227783203125,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0008605717292081866,
      "slope": 0.0024650823801646614,
      "p": 0.6141765402941943
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9987702742218971,
     "mean_lora": 0.9984083436429501,
     "mean_diff": -0.00036193057894706726,
     "median_diff": -0.00023701786994934082,
     "sd_diff": 0.0007275985969206872,
     "n_up": 3,
     "n_down": 13,
     "n_better": 3,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.010986328125,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0003110047555757665,
      "slope": -0.00013073988974697184,
      "p": 0.17045587654005107
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2146054795011878,
     "mean_lora": 0.21272835414856672,
     "mean_diff": -0.0018771253526210785,
     "median_diff": -0.0008683204650878906,
     "sd_diff": 0.007251387682316336,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.40374755859375,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.002442451231186532,
      "slope": 0.001451339185934688,
      "p": 0.2730412305340393
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.37261962890625,
     "mean_diff": -0.05344390869140625,
     "median_diff": -0.04833984375,
     "sd_diff": 0.18475712450163828,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.280059814453125
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.15922145172953606,
     "mean_diff": -0.14296557754278183,
     "median_diff": -0.009774327278137207,
     "sd_diff": 0.28052182209752863,
     "n_up": 3,
     "n_down": 10,
     "n_better": 3,
     "sign_p": 0.09228515625,
     "wilcoxon_p": 0.039794921875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.014928702047425385,
     "slope": -0.09887859511867278,
     "p": 0.7742347223119997
    }
   },
   "sign_p_lt_0.05": [
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": []
  },
  {
   "arm": "vjs_rw",
   "ref": "base",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.2947172299027443,
     "mean_diff": -0.007469799369573593,
     "median_diff": -0.01172417402267456,
     "sd_diff": 0.29208712941274856,
     "n_up": 5,
     "n_down": 9,
     "n_better": 5,
     "sign_p": 0.4239501953125,
     "wilcoxon_p": 0.463134765625,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.01347391714025219,
      "slope": -0.08090151961334421,
      "p": 0.8611333103594063
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.02571868896484375,
     "median_diff": 0.041015625,
     "sd_diff": 0.1951641013317442,
     "n_up": 10,
     "n_down": 5,
     "n_better": 10,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.5330810546875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.03028290226948895,
      "slope": 0.061499758380573304,
      "p": 0.5573121930415172
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.6875,
     "mean_lora": 3.375,
     "mean_diff": -0.3125,
     "median_diff": 0.0,
     "sd_diff": 0.6020797289396148,
     "n_up": 0,
     "n_down": 4,
     "n_better": 0,
     "sign_p": 0.125,
     "wilcoxon_p": 0.125,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.2627266625556155,
      "slope": 0.6706628332880553,
      "p": 0.06048984848304003
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.3125,
     "mean_lora": 4.5,
     "mean_diff": 0.1875,
     "median_diff": 0.0,
     "sd_diff": 0.4031128874149275,
     "n_up": 3,
     "n_down": 0,
     "n_better": 3,
     "sign_p": 0.25,
     "wilcoxon_p": 0.25,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.18823017575035067,
      "slope": 0.009838635757057443,
      "p": 0.09591711169641642
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 544.1799178123474,
     "mean_lora": 543.8038272857666,
     "mean_diff": -0.37609052658081055,
     "median_diff": 0.180816650390625,
     "sd_diff": 116.5681131236097,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -6.5629854028558965,
      "slope": -83.3643203374568,
      "p": 0.820133490146691
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.6409911885857582,
     "mean_lora": 1.5667760465294123,
     "mean_diff": -0.07421514205634594,
     "median_diff": 0.00851297378540039,
     "sd_diff": 0.5176762179747579,
     "n_up": 8,
     "n_down": 8,
     "n_better": null,
     "sign_p": 1.0,
     "wilcoxon_p": 0.899932861328125,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.018658397952094674,
     "mean_lora": 0.01707850479579065,
     "mean_diff": -0.0015798931563040242,
     "median_diff": -0.0005957134999334812,
     "sd_diff": 0.012706853089501879,
     "n_up": 7,
     "n_down": 9,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.899932861328125,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.00033383701161840917,
      "slope": 0.016789783191947256,
      "p": 0.8924567288652165
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.0564872941467911,
     "mean_lora": 0.05839656596072018,
     "mean_diff": 0.001909271813929081,
     "median_diff": -0.0009755361825227737,
     "sd_diff": 0.0070368226056069655,
     "n_up": 6,
     "n_down": 10,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.979949951171875,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0021488056753598966,
      "slope": 0.0032275605057651958,
      "p": 0.24941939223601015
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9987702742218971,
     "mean_lora": 0.9982990100979805,
     "mean_diff": -0.000471264123916626,
     "median_diff": -0.00020518898963928223,
     "sd_diff": 0.0008664075947248622,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.09344482421875,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0005046924450899063,
      "slope": -0.00045042453934671073,
      "p": 0.03650483888470442
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2146054795011878,
     "mean_lora": 0.212683348916471,
     "mean_diff": -0.0019221305847167969,
     "median_diff": -0.0028245821595191956,
     "sd_diff": 0.00436883644922723,
     "n_up": 4,
     "n_down": 12,
     "n_better": 4,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.129730224609375,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0020166812035082885,
      "slope": -0.0012740071119139863,
      "p": 0.09593088570305718
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.02571868896484375,
     "median_diff": 0.041015625,
     "sd_diff": 0.1951641013317442,
     "n_up": 10,
     "n_down": 5,
     "n_better": 10,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.5330810546875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.2947172299027443,
     "mean_diff": -0.007469799369573593,
     "median_diff": -0.01172417402267456,
     "sd_diff": 0.29208712941274856,
     "n_up": 5,
     "n_down": 9,
     "n_better": 5,
     "sign_p": 0.4239501953125,
     "wilcoxon_p": 0.463134765625
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.03028290226948895,
     "slope": 0.061499758380573304,
     "p": 0.5573121930415172
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": [
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_rw_contrastive",
   "ref": "base",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.20859653875231743,
     "mean_diff": -0.09359049052000046,
     "median_diff": -0.0338134765625,
     "sd_diff": 0.2215840008018832,
     "n_up": 4,
     "n_down": 11,
     "n_better": 4,
     "sign_p": 0.11846923828125,
     "wilcoxon_p": 0.063720703125,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.08345201213135818,
      "slope": -0.048032870453933625,
      "p": 0.2040417743434713
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.39642333984375,
     "mean_diff": -0.02964019775390625,
     "median_diff": -0.0302734375,
     "sd_diff": 0.15795908008633464,
     "n_up": 6,
     "n_down": 9,
     "n_better": 6,
     "sign_p": 0.60723876953125,
     "wilcoxon_p": 0.39617919921875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0225064885962826,
      "slope": -0.0337972341301271,
      "p": 0.622118204383806
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.6875,
     "mean_lora": 3.375,
     "mean_diff": -0.3125,
     "median_diff": 0.0,
     "sd_diff": 0.7932002689527196,
     "n_up": 2,
     "n_down": 6,
     "n_better": 2,
     "sign_p": 0.2890625,
     "wilcoxon_p": 0.234375,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.35041314419504316,
      "slope": 0.17962036055251568,
      "p": 0.14023366682724026
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.3125,
     "mean_lora": 4.375,
     "mean_diff": 0.0625,
     "median_diff": 0.0,
     "sd_diff": 0.25,
     "n_up": 1,
     "n_down": 0,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0832941327247717,
      "slope": -0.09851595526304792,
      "p": 0.25240016654304454
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 544.1799178123474,
     "mean_lora": 537.8698377609253,
     "mean_diff": -6.310080051422119,
     "median_diff": 35.80332946777344,
     "sd_diff": 214.798633618872,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.979949951171875,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 7.61471572889703,
      "slope": -65.97123218833651,
      "p": 0.9014416016039548
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.6409911885857582,
     "mean_lora": 1.8520649448037148,
     "mean_diff": 0.21107375621795654,
     "median_diff": 0.11993968486785889,
     "sd_diff": 0.47989835839840617,
     "n_up": 11,
     "n_down": 5,
     "n_better": null,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.116668701171875,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.018658397952094674,
     "mean_lora": 0.01655759909772314,
     "mean_diff": -0.002100798854371533,
     "median_diff": -0.001037251204252243,
     "sd_diff": 0.008059594282436036,
     "n_up": 6,
     "n_down": 10,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.375457763671875,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.003906107266185206,
      "slope": 0.008552974297522315,
      "p": 0.06753735317247239
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.0564872941467911,
     "mean_lora": 0.059735524002462626,
     "mean_diff": 0.003248229855671525,
     "median_diff": 0.001309780403971672,
     "sd_diff": 0.008768169014320887,
     "n_up": 11,
     "n_down": 5,
     "n_better": 5,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.322509765625,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.001938453279033815,
      "slope": 0.006205302829240522,
      "p": 0.42211287900260885
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9987702742218971,
     "mean_lora": 0.9982362389564514,
     "mean_diff": -0.0005340352654457092,
     "median_diff": -0.00023704767227172852,
     "sd_diff": 0.0007672001059531897,
     "n_up": 3,
     "n_down": 13,
     "n_better": 3,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.00335693359375,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0004940955610180717,
      "slope": -0.00018922155526713365,
      "p": 0.03864864371358856
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2146054795011878,
     "mean_lora": 0.21299235615879297,
     "mean_diff": -0.0016131233423948288,
     "median_diff": -0.0011443868279457092,
     "sd_diff": 0.006176297190547939,
     "n_up": 7,
     "n_down": 9,
     "n_better": 7,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.4637451171875,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0017164052250300682,
      "slope": 0.0004893165521183485,
      "p": 0.344447813240885
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.39642333984375,
     "mean_diff": -0.02964019775390625,
     "median_diff": -0.0302734375,
     "sd_diff": 0.15795908008633464,
     "n_up": 6,
     "n_down": 9,
     "n_better": 6,
     "sign_p": 0.60723876953125,
     "wilcoxon_p": 0.39617919921875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.20859653875231743,
     "mean_diff": -0.09359049052000046,
     "median_diff": -0.0338134765625,
     "sd_diff": 0.2215840008018832,
     "n_up": 4,
     "n_down": 11,
     "n_better": 4,
     "sign_p": 0.11846923828125,
     "wilcoxon_p": 0.063720703125
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.0225064885962826,
     "slope": -0.0337972341301271,
     "p": 0.622118204383806
    }
   },
   "sign_p_lt_0.05": [
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_draft",
   "ref": "base",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": -0.3019544593989849,
     "median_diff": -0.09723353385925293,
     "sd_diff": 0.37730895846521245,
     "n_up": 2,
     "n_down": 14,
     "n_better": 2,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.000213623046875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.2248605116353719,
      "slope": -0.08706544894037574,
      "p": 0.18552802582235048
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.16071319580078125,
     "median_diff": -0.18994140625,
     "sd_diff": 0.2394646529025544,
     "n_up": 4,
     "n_down": 12,
     "n_better": 4,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.02496337890625,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.23944663654015858,
      "slope": 0.08891699755230047,
      "p": 0.031790421748326296
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 3.6875,
     "mean_lora": 2.0625,
     "mean_diff": -1.625,
     "median_diff": -2.0,
     "sd_diff": 1.1474609652039003,
     "n_up": 0,
     "n_down": 12,
     "n_better": 0,
     "sign_p": 0.00048828125,
     "wilcoxon_p": 0.00048828125,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -1.41729279204566,
      "slope": -0.23457251617398675,
      "p": 0.012159908644416063
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 4.3125,
     "mean_lora": 5.0,
     "mean_diff": 0.6875,
     "median_diff": 1.0,
     "sd_diff": 0.47871355387816905,
     "n_up": 11,
     "n_down": 0,
     "n_better": 11,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0009765625,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.7217022887678186,
      "slope": -0.03862608820460464,
      "p": 0.003650690848225236
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 544.1799178123474,
     "mean_lora": -400.81111335754395,
     "mean_diff": -944.9910311698914,
     "median_diff": -942.1205062866211,
     "sd_diff": 309.1760407973397,
     "n_up": 0,
     "n_down": 16,
     "n_better": 0,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -1071.5016260655907,
      "slope": 142.8737541639659,
      "p": 7.466599525687229e-07
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 1.6409911885857582,
     "mean_lora": 2.5264623910188675,
     "mean_diff": 0.8854712024331093,
     "median_diff": 0.9534790515899658,
     "sd_diff": 0.680706422805174,
     "n_up": 14,
     "n_down": 2,
     "n_better": null,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00030517578125,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.018658397952094674,
     "mean_lora": 0.03709617105778307,
     "mean_diff": 0.018437773105688393,
     "median_diff": 0.01652400055900216,
     "sd_diff": 0.01665227121929129,
     "n_up": 15,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 0.000762939453125,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.007641470903356689,
      "slope": 0.012192719732347573,
      "p": 0.24213116662078568
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.0564872941467911,
     "mean_lora": 0.0765161975286901,
     "mean_diff": 0.020028903381899,
     "median_diff": 0.012478526681661606,
     "sd_diff": 0.017386815750141314,
     "n_up": 16,
     "n_down": 0,
     "n_better": 0,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.01249312855303818,
      "slope": 0.008510468559738497,
      "p": 0.1005061483860122
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9987702742218971,
     "mean_lora": 0.9949040599167347,
     "mean_diff": -0.00386621430516243,
     "median_diff": -0.003860563039779663,
     "sd_diff": 0.0018995040098745608,
     "n_up": 0,
     "n_down": 16,
     "n_better": 0,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0029109370747251685,
      "slope": -0.0010788348935711722,
      "p": 0.0018237793727568434
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2146054795011878,
     "mean_lora": 0.20922940596938133,
     "mean_diff": -0.005376073531806469,
     "median_diff": -0.006185755133628845,
     "sd_diff": 0.013675581212693164,
     "n_up": 5,
     "n_down": 11,
     "n_better": 5,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.116668701171875,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0011438056566042895,
      "slope": -0.004779678733280878,
      "p": 0.8453614131444412
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.42606353759765625,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.16071319580078125,
     "median_diff": -0.18994140625,
     "sd_diff": 0.2394646529025544,
     "n_up": 4,
     "n_down": 12,
     "n_better": 4,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.02496337890625
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.3021870292723179,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": -0.3019544593989849,
     "median_diff": -0.09723353385925293,
     "sd_diff": 0.37730895846521245,
     "n_up": 2,
     "n_down": 14,
     "n_better": 2,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.000213623046875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.23944663654015858,
     "slope": 0.08891699755230047,
     "p": 0.031790421748326296
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "Motion magnitude",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy PC (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "base",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.3021870292723179,
     "mean_diff": 0.30208976566791534,
     "median_diff": 0.0972905158996582,
     "sd_diff": 0.37728863488650977,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00030517578125,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.22429915380056079,
      "slope": -0.12937869977135313,
      "p": 0.07774341654902435
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.42606353759765625,
     "mean_diff": 0.13034820556640625,
     "median_diff": 0.138671875,
     "sd_diff": 0.2736056735947859,
     "n_up": 10,
     "n_down": 5,
     "n_better": 10,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.072998046875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.06622622064065718,
      "slope": -0.10664550435209019,
      "p": 0.4456689375236391
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 3.6875,
     "mean_diff": 1.625,
     "median_diff": 2.0,
     "sd_diff": 1.2041594578792296,
     "n_up": 12,
     "n_down": 0,
     "n_better": 12,
     "sign_p": 0.00048828125,
     "wilcoxon_p": 0.00048828125,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 1.3471098293836437,
      "slope": -0.4621774799109357,
      "p": 0.0027808682007710145
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.3125,
     "mean_diff": -0.6875,
     "median_diff": -1.0,
     "sd_diff": 0.47871355387816905,
     "n_up": 0,
     "n_down": 11,
     "n_better": 0,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0009765625,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.7147957015927209,
      "slope": -0.0453972824822977,
      "p": 0.00040939225756576273
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": 544.1799178123474,
     "mean_diff": 933.7550225257874,
     "median_diff": 991.2185897827148,
     "sd_diff": 323.1089409454031,
     "n_up": 16,
     "n_down": 0,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 973.4690085126817,
      "slope": 66.05095070448213,
      "p": 2.0170432462797713e-07
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 1.6409911885857582,
     "mean_diff": -0.6012628972530365,
     "median_diff": -0.6035456359386444,
     "sd_diff": 0.8152393806853011,
     "n_up": 3,
     "n_down": 13,
     "n_better": null,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.010986328125,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.018658397952094674,
     "mean_diff": -0.012998402497032657,
     "median_diff": -0.014064371585845947,
     "sd_diff": 0.015015962762004047,
     "n_up": 3,
     "n_down": 13,
     "n_better": 13,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.00628662109375,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.006689026263032361,
      "slope": 0.01049353995203374,
      "p": 0.11787114002677054
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.0564872941467911,
     "mean_diff": -0.015176629414781928,
     "median_diff": -0.01164557971060276,
     "sd_diff": 0.012810541488445855,
     "n_up": 0,
     "n_down": 16,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.01278061721266818,
      "slope": 0.003984965999166595,
      "p": 0.006807314102568877
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9987702742218971,
     "mean_diff": 0.0030896328389644623,
     "median_diff": 0.0032731592655181885,
     "sd_diff": 0.0018453341102024174,
     "n_up": 15,
     "n_down": 1,
     "n_better": 15,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 6.103515625e-05,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.002383544087598286,
      "slope": -0.0011743427951268124,
      "p": 0.00037887582827731754
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.2146054795011878,
     "mean_diff": 0.004701313562691212,
     "median_diff": 0.0030327290296554565,
     "sd_diff": 0.012687659887682381,
     "n_up": 10,
     "n_down": 6,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.21142578125,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.005267201198358051,
      "slope": 0.0009411650681460403,
      "p": 0.2218481790367482
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.42606353759765625,
     "mean_diff": 0.13034820556640625,
     "median_diff": 0.138671875,
     "sd_diff": 0.2736056735947859,
     "n_up": 10,
     "n_down": 5,
     "n_better": 10,
     "sign_p": 0.3017578125,
     "wilcoxon_p": 0.072998046875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.3021870292723179,
     "mean_diff": 0.30208976566791534,
     "median_diff": 0.0972905158996582,
     "sd_diff": 0.37728863488650977,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00030517578125
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.06622622064065718,
     "slope": -0.10664550435209019,
     "p": 0.4456689375236391
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "Motion magnitude",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "PGML translation",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "videorepa",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.219584658741951,
     "mean_diff": 0.21948739513754845,
     "median_diff": 0.041112422943115234,
     "sd_diff": 0.3250775660373609,
     "n_up": 13,
     "n_down": 2,
     "n_better": 13,
     "sign_p": 0.00738525390625,
     "wilcoxon_p": 0.00042724609375,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.18965629415546556,
      "slope": -0.059144979790711906,
      "p": 0.07294526782157301
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.4266242980957031,
     "mean_diff": 0.13090896606445312,
     "median_diff": 0.14453125,
     "sd_diff": 0.2465813052918981,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.090789794921875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.10987203449852716,
      "slope": -0.04170911737627744,
      "p": 0.16144571644440261
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 3.5,
     "mean_diff": 1.4375,
     "median_diff": 1.0,
     "sd_diff": 1.2632629707758134,
     "n_up": 11,
     "n_down": 0,
     "n_better": 11,
     "sign_p": 0.0009765625,
     "wilcoxon_p": 0.0009765625,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 1.4218712216921638,
      "slope": -0.03098657933294768,
      "p": 0.002389731372647154
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.4375,
     "mean_diff": -0.5625,
     "median_diff": -0.5,
     "sd_diff": 0.6291528696058958,
     "n_up": 0,
     "n_down": 8,
     "n_better": 0,
     "sign_p": 0.0078125,
     "wilcoxon_p": 0.0078125,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.5460556740682716,
      "slope": 0.032603534327751295,
      "p": 0.012769952435570664
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": 516.2028651237488,
     "mean_diff": 905.7779698371887,
     "median_diff": 929.0999946594238,
     "sd_diff": 362.09566064047306,
     "n_up": 16,
     "n_down": 0,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 938.8635749924673,
      "slope": 65.59756039335402,
      "p": 5.715914932331026e-07
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 1.7378815915435553,
     "mean_diff": -0.5043724942952394,
     "median_diff": -0.6181503534317017,
     "sd_diff": 0.8400901783196667,
     "n_up": 4,
     "n_down": 12,
     "n_better": null,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.03863525390625,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.022919108661881182,
     "mean_diff": -0.008737691787246149,
     "median_diff": -0.011670500040054321,
     "sd_diff": 0.01672314469907123,
     "n_up": 4,
     "n_down": 12,
     "n_better": 12,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.02496337890625,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.002393793765858806,
      "slope": 0.012577803296453909,
      "p": 0.5538739861509929
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.061524164164438844,
     "mean_diff": -0.010139759397134185,
     "median_diff": -0.007877493277192116,
     "sd_diff": 0.018316838758823915,
     "n_up": 2,
     "n_down": 14,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00628662109375,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.006646304683648661,
      "slope": 0.006926338674290584,
      "p": 0.2293936062503616
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9984640963375568,
     "mean_diff": 0.002783454954624176,
     "median_diff": 0.0026368796825408936,
     "sd_diff": 0.001888809364452278,
     "n_up": 15,
     "n_down": 1,
     "n_better": 15,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 0.00042724609375,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0022866146460233127,
      "slope": -0.0009850662243092762,
      "p": 0.0005785830391985049
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.211672343313694,
     "mean_diff": 0.0017681773751974106,
     "median_diff": 0.0027991384267807007,
     "sd_diff": 0.009978253828061768,
     "n_up": 11,
     "n_down": 5,
     "n_better": 11,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.375457763671875,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.0002447500455871332,
      "slope": -0.0039909539944227345,
      "p": 0.9330515204119356
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.4266242980957031,
     "mean_diff": 0.13090896606445312,
     "median_diff": 0.14453125,
     "sd_diff": 0.2465813052918981,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.090789794921875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.219584658741951,
     "mean_diff": 0.21948739513754845,
     "median_diff": 0.041112422943115234,
     "sd_diff": 0.3250775660373609,
     "n_up": 13,
     "n_down": 2,
     "n_better": 13,
     "sign_p": 0.00738525390625,
     "wilcoxon_p": 0.00042724609375
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.10987203449852716,
     "slope": -0.04170911737627744,
     "p": 0.16144571644440261
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "aprx_vjs_loss",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.15922145172953606,
     "mean_diff": 0.15912418812513351,
     "median_diff": 0.02081391215324402,
     "sd_diff": 0.3139863870848435,
     "n_up": 12,
     "n_down": 4,
     "n_better": 12,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.001678466796875,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.15812180651952673,
      "slope": -0.004733959900057555,
      "p": 0.07589565470533573
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.37261962890625,
     "mean_diff": 0.076904296875,
     "median_diff": -0.00634765625,
     "sd_diff": 0.31768350139360174,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.4637451171875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.056436287614353924,
      "slope": -0.09666451831511014,
      "p": 0.47737570216622294
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 3.4375,
     "mean_diff": 1.375,
     "median_diff": 1.0,
     "sd_diff": 1.0878112581387147,
     "n_up": 12,
     "n_down": 0,
     "n_better": 12,
     "sign_p": 0.00048828125,
     "wilcoxon_p": 0.00048828125,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 1.4199945918081287,
      "slope": 0.21249651045841206,
      "p": 0.00015572355137977886
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.3125,
     "mean_diff": -0.6875,
     "median_diff": -1.0,
     "sd_diff": 0.704154339142587,
     "n_up": 0,
     "n_down": 9,
     "n_better": 0,
     "sign_p": 0.00390625,
     "wilcoxon_p": 0.00390625,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.720677689758156,
      "slope": -0.15668868224750268,
      "p": 0.0011875493474882174
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": 475.9619483947754,
     "mean_diff": 865.5370531082153,
     "median_diff": 947.5111312866211,
     "sd_diff": 354.44298029194476,
     "n_up": 16,
     "n_down": 0,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 859.5954048501942,
      "slope": -28.060695084974604,
      "p": 2.355100539100043e-07
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 2.0305113531649113,
     "mean_diff": -0.21174273267388344,
     "median_diff": -0.2479856014251709,
     "sd_diff": 1.2405388166578515,
     "n_up": 6,
     "n_down": 10,
     "n_better": null,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.348388671875,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.021613704462652095,
     "mean_diff": -0.010043095986475237,
     "median_diff": -0.015005891676992178,
     "sd_diff": 0.021683034011322717,
     "n_up": 4,
     "n_down": 12,
     "n_better": 12,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.02899169921875,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.007167931978410582,
      "slope": 0.013578572316306374,
      "p": 0.0655271617132535
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.058308065170422196,
     "mean_diff": -0.013355858391150832,
     "median_diff": -0.012068824842572212,
     "sd_diff": 0.01268397639334083,
     "n_up": 2,
     "n_down": 14,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00042724609375,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.012817904798009342,
      "slope": 0.002540600030745905,
      "p": 0.0013947626497049844
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9984083436429501,
     "mean_diff": 0.002727702260017395,
     "median_diff": 0.002976715564727783,
     "sd_diff": 0.001862002208435582,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.000152587890625,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.002620358072459798,
      "slope": -0.0005069557108386044,
      "p": 5.582798854372278e-05
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.21272835414856672,
     "mean_diff": 0.002824188210070133,
     "median_diff": 0.0017125457525253296,
     "sd_diff": 0.011268676117517334,
     "n_up": 9,
     "n_down": 7,
     "n_better": 9,
     "sign_p": 0.803619384765625,
     "wilcoxon_p": 0.668548583984375,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.002418451690272483,
      "slope": -0.0019161768372119151,
      "p": 0.41743046937727046
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.37261962890625,
     "mean_diff": 0.076904296875,
     "median_diff": -0.00634765625,
     "sd_diff": 0.31768350139360174,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.4637451171875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.15922145172953606,
     "mean_diff": 0.15912418812513351,
     "median_diff": 0.02081391215324402,
     "sd_diff": 0.3139863870848435,
     "n_up": 12,
     "n_down": 4,
     "n_better": 12,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.001678466796875
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.056436287614353924,
     "slope": -0.09666451831511014,
     "p": 0.47737570216622294
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "PGML translation",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_rw",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.2947172299027443,
     "mean_diff": 0.29461996629834175,
     "median_diff": 0.013783901929855347,
     "sd_diff": 0.39486321310137273,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00042724609375,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.2714050835982802,
      "slope": -0.03436807912185679,
      "p": 0.06481308116503803
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.15606689453125,
     "median_diff": 0.15771484375,
     "sd_diff": 0.22716698520252773,
     "n_up": 11,
     "n_down": 4,
     "n_better": 11,
     "sign_p": 0.11846923828125,
     "wilcoxon_p": 0.0120849609375,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.05284554501967424,
      "slope": -0.15281229515190548,
      "p": 0.43609430560771245
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 3.375,
     "mean_diff": 1.3125,
     "median_diff": 1.0,
     "sd_diff": 1.3022416570411703,
     "n_up": 10,
     "n_down": 0,
     "n_better": 10,
     "sign_p": 0.001953125,
     "wilcoxon_p": 0.001953125,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 1.2189271147280325,
      "slope": -0.138528390009004,
      "p": 0.016197095423911196
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.5,
     "mean_diff": -0.5,
     "median_diff": -0.5,
     "sd_diff": 0.5163977794943222,
     "n_up": 0,
     "n_down": 8,
     "n_better": 0,
     "sign_p": 0.0078125,
     "wilcoxon_p": 0.0078125,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.644842366863271,
      "slope": -0.21442942395486272,
      "p": 0.001770337334835181
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": 543.8038272857666,
     "mean_diff": 933.3789319992065,
     "median_diff": 980.9272155761719,
     "sd_diff": 345.495340982075,
     "n_up": 16,
     "n_down": 0,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 904.0765337133112,
      "slope": -43.38023826186042,
      "p": 2.2980498573715508e-06
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 1.5667760465294123,
     "mean_diff": -0.6754780393093824,
     "median_diff": -0.9330356419086456,
     "sd_diff": 0.7975006400297224,
     "n_up": 4,
     "n_down": 12,
     "n_better": null,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.005157470703125,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.01707850479579065,
     "mean_diff": -0.014578295653336681,
     "median_diff": -0.014921596739441156,
     "sd_diff": 0.01559796721284975,
     "n_up": 2,
     "n_down": 14,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00335693359375,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.008926217747513999,
      "slope": 0.008367522816287914,
      "p": 0.08683053520453347
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.05839656596072018,
     "mean_diff": -0.013267357600852847,
     "median_diff": -0.010083045810461044,
     "sd_diff": 0.01583535620811804,
     "n_up": 2,
     "n_down": 14,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.002685546875,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.008973170529541927,
      "slope": 0.006357256374613383,
      "p": 0.10383413348610772
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9982990100979805,
     "mean_diff": 0.0026183687150478363,
     "median_diff": 0.0028832554817199707,
     "sd_diff": 0.0020036921564007717,
     "n_up": 15,
     "n_down": 1,
     "n_better": 15,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 0.000762939453125,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0016853759905199124,
      "slope": -0.0013812332455424127,
      "p": 0.010998037616067097
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.212683348916471,
     "mean_diff": 0.002779182977974415,
     "median_diff": 2.7731060981750488e-05,
     "sd_diff": 0.014323480972105807,
     "n_up": 8,
     "n_down": 8,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.860260009765625,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0034564638657888745,
      "slope": 0.0010026689964738463,
      "p": 0.4935964175150761
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.4517822265625,
     "mean_diff": 0.15606689453125,
     "median_diff": 0.15771484375,
     "sd_diff": 0.22716698520252773,
     "n_up": 11,
     "n_down": 4,
     "n_better": 11,
     "sign_p": 0.11846923828125,
     "wilcoxon_p": 0.0120849609375
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.2947172299027443,
     "mean_diff": 0.29461996629834175,
     "median_diff": 0.013783901929855347,
     "sd_diff": 0.39486321310137273,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.00042724609375
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.05284554501967424,
     "slope": -0.15281229515190548,
     "p": 0.43609430560771245
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_rw_contrastive",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.20859653875231743,
     "mean_diff": 0.2084992751479149,
     "median_diff": 0.009800910949707031,
     "sd_diff": 0.35046732582086243,
     "n_up": 13,
     "n_down": 3,
     "n_better": 13,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.000762939453125,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.21249354455522743,
      "slope": 0.01023675183967621,
      "p": 0.04723860605513218
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.39642333984375,
     "mean_diff": 0.1007080078125,
     "median_diff": 0.0458984375,
     "sd_diff": 0.2670466953644742,
     "n_up": 8,
     "n_down": 7,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.17327880859375,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.04419966247417119,
      "slope": -0.1448229573699193,
      "p": 0.49083767808018397
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 3.375,
     "mean_diff": 1.3125,
     "median_diff": 1.0,
     "sd_diff": 0.9464847243000456,
     "n_up": 13,
     "n_down": 0,
     "n_better": 13,
     "sign_p": 0.000244140625,
     "wilcoxon_p": 0.000244140625,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 1.2816226492514737,
      "slope": -0.07913431590283627,
      "p": 0.00024637577721655876
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 4.375,
     "mean_diff": -0.625,
     "median_diff": -1.0,
     "sd_diff": 0.5,
     "n_up": 0,
     "n_down": 10,
     "n_better": 0,
     "sign_p": 0.001953125,
     "wilcoxon_p": 0.001953125,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.6713707686045318,
      "slope": -0.11884177115109111,
      "p": 0.00021014410009902518
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": 537.8698377609253,
     "mean_diff": 927.4449424743652,
     "median_diff": 923.1242980957031,
     "sd_diff": 329.09195267347275,
     "n_up": 16,
     "n_down": 0,
     "n_better": 16,
     "sign_p": 3.0517578125e-05,
     "wilcoxon_p": 3.0517578125e-05,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 911.2608327347914,
      "slope": -41.477601597628365,
      "p": 9.221586937794749e-08
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 1.8520649448037148,
     "mean_diff": -0.39018914103507996,
     "median_diff": -0.34184932708740234,
     "sd_diff": 1.0036932876869782,
     "n_up": 5,
     "n_down": 11,
     "n_better": null,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.129730224609375,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.01655759909772314,
     "mean_diff": -0.01509920135140419,
     "median_diff": -0.013393856585025787,
     "sd_diff": 0.01190853650193704,
     "n_up": 1,
     "n_down": 15,
     "n_better": 15,
     "sign_p": 0.000518798828125,
     "wilcoxon_p": 9.1552734375e-05,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.012589810891528276,
      "slope": 0.006431215520808938,
      "p": 0.0004882883851190416
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.059735524002462626,
     "mean_diff": -0.011928399559110403,
     "median_diff": -0.0104251429438591,
     "sd_diff": 0.015127917027236964,
     "n_up": 2,
     "n_down": 14,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.004180908203125,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.009921063430206671,
      "slope": 0.005144520740835434,
      "p": 0.025364761804884964
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9982362389564514,
     "mean_diff": 0.002555597573518753,
     "median_diff": 0.0032501518726348877,
     "sd_diff": 0.0017981366429041868,
     "n_up": 14,
     "n_down": 2,
     "n_better": 14,
     "sign_p": 0.004180908203125,
     "wilcoxon_p": 0.000213623046875,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0021864851928874076,
      "slope": -0.0009459832215016981,
      "p": 0.00015166068772980127
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.21299235615879297,
     "mean_diff": 0.003088190220296383,
     "median_diff": 0.002713412046432495,
     "sd_diff": 0.011302845781044362,
     "n_up": 10,
     "n_down": 6,
     "n_better": 10,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.4637451171875,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.002663251479592067,
      "slope": -0.0010890583463626215,
      "p": 0.4101839736395949
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.39642333984375,
     "mean_diff": 0.1007080078125,
     "median_diff": 0.0458984375,
     "sd_diff": 0.2670466953644742,
     "n_up": 8,
     "n_down": 7,
     "n_better": 8,
     "sign_p": 1.0,
     "wilcoxon_p": 0.17327880859375
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.20859653875231743,
     "mean_diff": 0.2084992751479149,
     "median_diff": 0.009800910949707031,
     "sd_diff": 0.35046732582086243,
     "n_up": 13,
     "n_down": 3,
     "n_better": 13,
     "sign_p": 0.021270751953125,
     "wilcoxon_p": 0.000762939453125
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": 0.04419966247417119,
     "slope": -0.1448229573699193,
     "p": 0.49083767808018397
    }
   },
   "sign_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ],
   "adj_p_lt_0.05": [
    "VideoPhy SA (0–1)",
    "VideoPhy-2 SA (1–5)",
    "VideoPhy-2 PC (1–5)",
    "exact VJS",
    "LPMC translation",
    "PGML translation",
    "CLIP Temporal"
   ]
  },
  {
   "arm": "vjs_draft",
   "ref": "baseline",
   "n_pairs": 16,
   "metrics": {
    "videophy_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": 0.00013530626893043518,
     "median_diff": 3.337860107421875e-06,
     "sd_diff": 0.0003994684826621883,
     "n_up": 8,
     "n_down": 5,
     "n_better": 8,
     "sign_p": 0.5810546875,
     "wilcoxon_p": 0.197265625,
     "name": "VideoPhy SA (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.00016636287709421546,
      "slope": -0.00010927410493547322,
      "p": 0.15333225786294294
     }
    },
    "videophy_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.030364990234375,
     "median_diff": -0.04638671875,
     "sd_diff": 0.09843104406914131,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.1072998046875,
     "name": "VideoPhy PC (0–1)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.01986113518140445,
      "slope": -0.03695829735276514,
      "p": 0.46923376451069787
     }
    },
    "videophy2_sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.0625,
     "mean_lora": 2.0625,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.3651483716701107,
     "n_up": 1,
     "n_down": 1,
     "n_better": 1,
     "sign_p": 1.0,
     "wilcoxon_p": 1.0,
     "name": "VideoPhy-2 SA (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.04502074657519818,
      "slope": 0.15840756851448548,
      "p": 0.6524295702214344
     }
    },
    "videophy2_pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 5.0,
     "mean_lora": 5.0,
     "mean_diff": 0.0,
     "median_diff": 0.0,
     "sd_diff": 0.0,
     "n_up": 0,
     "n_down": 0,
     "n_better": 0,
     "sign_p": null,
     "wilcoxon_p": null,
     "name": "VideoPhy-2 PC (1–5)",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0,
      "slope": 0.0,
      "p": null
     }
    },
    "jepa_score": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": -389.57510471343994,
     "mean_lora": -400.81111335754395,
     "mean_diff": -11.236008644104004,
     "median_diff": -45.85438537597656,
     "sd_diff": 130.52130756688794,
     "n_up": 6,
     "n_down": 10,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.632171630859375,
     "name": "exact VJS",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -16.990807960180785,
      "slope": 20.248526208375832,
      "p": 0.6483474985356223
     }
    },
    "u_mag": {
     "direction": 0,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 2.2422540858387947,
     "mean_lora": 2.5264623910188675,
     "mean_diff": 0.2842083051800728,
     "median_diff": 0.21924281120300293,
     "sd_diff": 0.694262619434916,
     "n_up": 12,
     "n_down": 4,
     "n_better": null,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.104583740234375,
     "name": "Motion magnitude",
     "adj": {
      "method": "none",
      "n": 0,
      "effect": null,
      "slope": null,
      "p": null
     }
    },
    "lpmc_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.03165680044912733,
     "mean_lora": 0.03709617105778307,
     "mean_diff": 0.005439370608655736,
     "median_diff": 0.0014882655814290047,
     "sd_diff": 0.010813205073490331,
     "n_up": 11,
     "n_down": 5,
     "n_better": 5,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.104583740234375,
     "name": "LPMC translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.001727415293453743,
      "slope": 0.01306068558710879,
      "p": 0.3143208308489939
     }
    },
    "pgml_trans": {
     "direction": -1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.07166392356157303,
     "mean_lora": 0.0765161975286901,
     "mean_diff": 0.004852273967117071,
     "median_diff": 0.002181435003876686,
     "sd_diff": 0.017128829357449804,
     "n_up": 10,
     "n_down": 6,
     "n_better": 6,
     "sign_p": 0.454498291015625,
     "wilcoxon_p": 0.375457763671875,
     "name": "PGML translation",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0011642616032216664,
      "slope": 0.012976441211169747,
      "p": 0.7802274447124162
     }
    },
    "clip_temp": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.9956806413829327,
     "mean_lora": 0.9949040599167347,
     "mean_diff": -0.0007765814661979675,
     "median_diff": -0.0008013248443603516,
     "sd_diff": 0.001649530768537528,
     "n_up": 4,
     "n_down": 12,
     "n_better": 4,
     "sign_p": 0.076812744140625,
     "wilcoxon_p": 0.083251953125,
     "name": "CLIP Temporal",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": -0.00021807090429747382,
      "slope": -0.001965145112654694,
      "p": 0.41654716901893574
     }
    },
    "clip_text": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.2099041659384966,
     "mean_lora": 0.20922940596938133,
     "mean_diff": -0.0006747599691152573,
     "median_diff": -0.0012818202376365662,
     "sd_diff": 0.006933934871208612,
     "n_up": 5,
     "n_down": 11,
     "n_better": 5,
     "sign_p": 0.210113525390625,
     "wilcoxon_p": 0.375457763671875,
     "name": "CLIP text score",
     "adj": {
      "method": "regression",
      "n": 16,
      "effect": 0.0013662287418008804,
      "slope": -0.007181312698173893,
      "p": 0.330044156163388
     }
    }
   },
   "joint": {
    "n": 16,
    "pc": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 0.29571533203125,
     "mean_lora": 0.265350341796875,
     "mean_diff": -0.030364990234375,
     "median_diff": -0.04638671875,
     "sd_diff": 0.09843104406914131,
     "n_up": 4,
     "n_down": 10,
     "n_better": 4,
     "sign_p": 0.1795654296875,
     "wilcoxon_p": 0.1072998046875
    },
    "sa": {
     "direction": 1,
     "n": 16,
     "n_dropped_invalid": 0,
     "mean_base": 9.726360440254211e-05,
     "mean_lora": 0.0002325698733329773,
     "mean_diff": 0.00013530626893043518,
     "median_diff": 3.337860107421875e-06,
     "sd_diff": 0.0003994684826621883,
     "n_up": 8,
     "n_down": 5,
     "n_better": 8,
     "sign_p": 0.5810546875,
     "wilcoxon_p": 0.197265625
    },
    "pc_adj": {
     "method": "regression",
     "n": 16,
     "effect": -0.01986113518140445,
     "slope": -0.03695829735276514,
     "p": 0.46923376451069787
    }
   },
   "sign_p_lt_0.05": [],
   "adj_p_lt_0.05": []
  }
 ],
 "jepa_sign": 1.0,
 "definition": "VideoPhy SA·PC: 짝 검정·판정 = video 별 원점수 (0–1) 의 짝 차이 (같은 prompt·seed, 부호 검정 양쪽); arm 요약 = 원점수 평균 (videophy_*_raw_mean) 과 ≥0.5 비율 (videophy_SA·videophy_PC, VideoREPA 표). u_mag 보정 = Δ원점수 ~ Δu_mag 회귀 절편 (u_mag 양쪽 valid_frac ≥ min_valid 인 짝만, 식별 불가면 없음). 판정 = PC·SA 둘 다 유효한 공통 짝 (교집합) 에서. 판정 기준 arm = --verdict_ref (기본 videorepa = SOTA baseline VideoREPA; B 가설은 VideoREPA 를 정량으로 이겨야 함, base·baseline 대비는 2 차 줄). 전체 판정 = 판정 arm (기본 VJS loss: aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 − verdict_ref 에서 예면 예.",
 "metrics_name": "pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl",
 "note": "짝 = 같은 prompt·seed. 부호 검정·Wilcoxon 양쪽, 다중 비교 보정 없음. adj = Δmetric ~ Δu_mag 회귀 절편 (짝 적으면 subset).",
 "verdict_ref": "videorepa",
 "verdict": {
  "arm": "aprx_vjs_loss",
  "ref": "videorepa",
  "n_pairs": 16,
  "n_joint": 16,
  "n_pc": 16,
  "n_sa": 16,
  "min_pairs": 6,
  "pc_mean_diff": -0.054004669189453125,
  "pc_n_up": 5,
  "pc_n_down": 10,
  "pc_sign_p": 0.3017578125,
  "sa_mean_diff": -0.06036320701241493,
  "sa_sign_p": 0.1795654296875,
  "pc_adj_method": "regression",
  "pc_adj_n": 16,
  "pc_adj_effect": 0.001752117227025729,
  "pc_adj_p": 0.9785599341377849,
  "checks": {
   "pc_up": false,
   "pc_sig": false,
   "sa_not_down": false,
   "pc_adj_up": true
  },
  "verdict": "아니오",
  "reason": "모든 판정 arm 이 videorepa 를 못 이김: aprx_vjs_loss (못 미침: pc_up, pc_sig, sa_not_down); vjs_rw (못 미침: pc_up, pc_sig); vjs_rw_contrastive (못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up); vjs_draft (못 미침: pc_up, sa_not_down, pc_adj_up)",
  "judged_arms": [
   "aprx_vjs_loss",
   "vjs_rw",
   "vjs_rw_contrastive",
   "vjs_draft"
  ],
  "winning_arms": [],
  "per_arm": {
   "aprx_vjs_loss": {
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down"
   },
   "vjs_rw": {
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig"
   },
   "vjs_rw_contrastive": {
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
   },
   "vjs_draft": {
    "verdict": "아니오",
    "reason": "못 미침: pc_up, sa_not_down, pc_adj_up"
   }
  },
  "rule": "arm 마다 예 = arm − videorepa: VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝, 부호 검정 p<0.05, SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0; 통계는 PC·SA 둘 다 유효한 공통 짝에서, 그 짝 < 6 이거나 보정 불가면 판단 불가. 전체 = 판정 arm ['aprx_vjs_loss', 'vjs_rw', 'vjs_rw_contrastive', 'vjs_draft'] 중 하나라도 예면 예 (예 없고 판단 불가 있으면 판단 불가, 모두 아니오면 아니오). 사용자 규칙 (2026-11-17): B 가설은 SOTA baseline VideoREPA 를 이겨야 함; − base·− baseline 은 2 차 줄 (verdicts_vs)"
 },
 "verdicts_vs": {
  "videorepa": {
   "aprx_vjs_loss": {
    "arm": "aprx_vjs_loss",
    "ref": "videorepa",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.054004669189453125,
    "pc_n_up": 5,
    "pc_n_down": 10,
    "pc_sign_p": 0.3017578125,
    "sa_mean_diff": -0.06036320701241493,
    "sa_sign_p": 0.1795654296875,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.001752117227025729,
    "pc_adj_p": 0.9785599341377849,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down"
   },
   "vjs_rw": {
    "arm": "vjs_rw",
    "ref": "videorepa",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.025157928466796875,
    "pc_n_up": 7,
    "pc_n_down": 8,
    "pc_sign_p": 1.0,
    "sa_mean_diff": 0.0751325711607933,
    "sa_sign_p": 0.4239501953125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.034813565113375335,
    "pc_adj_p": 0.4172296957609767,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig"
   },
   "vjs_rw_contrastive": {
    "arm": "vjs_rw_contrastive",
    "ref": "videorepa",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.030200958251953125,
    "pc_n_up": 7,
    "pc_n_down": 9,
    "pc_sign_p": 0.803619384765625,
    "sa_mean_diff": -0.01098811998963356,
    "sa_sign_p": 0.803619384765625,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.022390223282032794,
    "pc_adj_p": 0.6484293969899322,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
   },
   "vjs_draft": {
    "arm": "vjs_draft",
    "ref": "videorepa",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.16127395629882812,
    "pc_n_up": 1,
    "pc_n_down": 14,
    "pc_sign_p": 0.0009765625,
    "sa_mean_diff": -0.219352088868618,
    "sa_sign_p": 0.021270751953125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.23073777320567146,
    "pc_adj_p": 0.008419066609371757,
    "checks": {
     "pc_up": false,
     "pc_sig": true,
     "sa_not_down": false,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, sa_not_down, pc_adj_up"
   }
  },
  "base": {
   "videorepa": {
    "arm": "videorepa",
    "ref": "base",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.000560760498046875,
    "pc_n_up": 6,
    "pc_n_down": 9,
    "pc_sign_p": 0.60723876953125,
    "sa_mean_diff": -0.0826023705303669,
    "sa_sign_p": 0.1795654296875,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.011198918393686875,
    "pc_adj_p": 0.8049075808224974,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down"
   },
   "aprx_vjs_loss": {
    "arm": "aprx_vjs_loss",
    "ref": "base",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.05344390869140625,
    "pc_n_up": 7,
    "pc_n_down": 9,
    "pc_sign_p": 0.803619384765625,
    "sa_mean_diff": -0.14296557754278183,
    "sa_sign_p": 0.09228515625,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.014928702047425385,
    "pc_adj_p": 0.7742347223119997,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
   },
   "vjs_rw": {
    "arm": "vjs_rw",
    "ref": "base",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.02571868896484375,
    "pc_n_up": 10,
    "pc_n_down": 5,
    "pc_sign_p": 0.3017578125,
    "sa_mean_diff": -0.007469799369573593,
    "sa_sign_p": 0.4239501953125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.03028290226948895,
    "pc_adj_p": 0.5573121930415172,
    "checks": {
     "pc_up": true,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_sig, sa_not_down"
   },
   "vjs_rw_contrastive": {
    "arm": "vjs_rw_contrastive",
    "ref": "base",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.02964019775390625,
    "pc_n_up": 6,
    "pc_n_down": 9,
    "pc_sign_p": 0.60723876953125,
    "sa_mean_diff": -0.09359049052000046,
    "sa_sign_p": 0.11846923828125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.0225064885962826,
    "pc_adj_p": 0.622118204383806,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
   },
   "vjs_draft": {
    "arm": "vjs_draft",
    "ref": "base",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.16071319580078125,
    "pc_n_up": 4,
    "pc_n_down": 12,
    "pc_sign_p": 0.076812744140625,
    "sa_mean_diff": -0.3019544593989849,
    "sa_sign_p": 0.004180908203125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.23944663654015858,
    "pc_adj_p": 0.031790421748326296,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": false,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
   }
  },
  "baseline": {
   "base": {
    "arm": "base",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.13034820556640625,
    "pc_n_up": 10,
    "pc_n_down": 5,
    "pc_sign_p": 0.3017578125,
    "sa_mean_diff": 0.30208976566791534,
    "sa_sign_p": 0.004180908203125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.06622622064065718,
    "pc_adj_p": 0.4456689375236391,
    "checks": {
     "pc_up": true,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_sig"
   },
   "videorepa": {
    "arm": "videorepa",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.13090896606445312,
    "pc_n_up": 9,
    "pc_n_down": 7,
    "pc_sign_p": 0.803619384765625,
    "sa_mean_diff": 0.21948739513754845,
    "sa_sign_p": 0.00738525390625,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.10987203449852716,
    "pc_adj_p": 0.16144571644440261,
    "checks": {
     "pc_up": true,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_sig"
   },
   "aprx_vjs_loss": {
    "arm": "aprx_vjs_loss",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.076904296875,
    "pc_n_up": 8,
    "pc_n_down": 8,
    "pc_sign_p": 1.0,
    "sa_mean_diff": 0.15912418812513351,
    "sa_sign_p": 0.076812744140625,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.056436287614353924,
    "pc_adj_p": 0.47737570216622294,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig"
   },
   "vjs_rw": {
    "arm": "vjs_rw",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.15606689453125,
    "pc_n_up": 11,
    "pc_n_down": 4,
    "pc_sign_p": 0.11846923828125,
    "sa_mean_diff": 0.29461996629834175,
    "sa_sign_p": 0.004180908203125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.05284554501967424,
    "pc_adj_p": 0.43609430560771245,
    "checks": {
     "pc_up": true,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_sig"
   },
   "vjs_rw_contrastive": {
    "arm": "vjs_rw_contrastive",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": 0.1007080078125,
    "pc_n_up": 8,
    "pc_n_down": 7,
    "pc_sign_p": 1.0,
    "sa_mean_diff": 0.2084992751479149,
    "sa_sign_p": 0.021270751953125,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": 0.04419966247417119,
    "pc_adj_p": 0.49083767808018397,
    "checks": {
     "pc_up": true,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": true
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_sig"
   },
   "vjs_draft": {
    "arm": "vjs_draft",
    "ref": "baseline",
    "n_pairs": 16,
    "n_joint": 16,
    "n_pc": 16,
    "n_sa": 16,
    "min_pairs": 6,
    "pc_mean_diff": -0.030364990234375,
    "pc_n_up": 4,
    "pc_n_down": 10,
    "pc_sign_p": 0.1795654296875,
    "sa_mean_diff": 0.00013530626893043518,
    "sa_sign_p": 0.5810546875,
    "pc_adj_method": "regression",
    "pc_adj_n": 16,
    "pc_adj_effect": -0.01986113518140445,
    "pc_adj_p": 0.46923376451069787,
    "checks": {
     "pc_up": false,
     "pc_sig": false,
     "sa_not_down": true,
     "pc_adj_up": false
    },
    "verdict": "아니오",
    "reason": "못 미침: pc_up, pc_sig, pc_adj_up"
   }
  }
 },
 "verdicts": {
  "aprx_vjs_loss": {
   "arm": "aprx_vjs_loss",
   "ref": "videorepa",
   "n_pairs": 16,
   "n_joint": 16,
   "n_pc": 16,
   "n_sa": 16,
   "min_pairs": 6,
   "pc_mean_diff": -0.054004669189453125,
   "pc_n_up": 5,
   "pc_n_down": 10,
   "pc_sign_p": 0.3017578125,
   "sa_mean_diff": -0.06036320701241493,
   "sa_sign_p": 0.1795654296875,
   "pc_adj_method": "regression",
   "pc_adj_n": 16,
   "pc_adj_effect": 0.001752117227025729,
   "pc_adj_p": 0.9785599341377849,
   "checks": {
    "pc_up": false,
    "pc_sig": false,
    "sa_not_down": false,
    "pc_adj_up": true
   },
   "verdict": "아니오",
   "reason": "못 미침: pc_up, pc_sig, sa_not_down"
  },
  "vjs_rw": {
   "arm": "vjs_rw",
   "ref": "videorepa",
   "n_pairs": 16,
   "n_joint": 16,
   "n_pc": 16,
   "n_sa": 16,
   "min_pairs": 6,
   "pc_mean_diff": 0.025157928466796875,
   "pc_n_up": 7,
   "pc_n_down": 8,
   "pc_sign_p": 1.0,
   "sa_mean_diff": 0.0751325711607933,
   "sa_sign_p": 0.4239501953125,
   "pc_adj_method": "regression",
   "pc_adj_n": 16,
   "pc_adj_effect": 0.034813565113375335,
   "pc_adj_p": 0.4172296957609767,
   "checks": {
    "pc_up": false,
    "pc_sig": false,
    "sa_not_down": true,
    "pc_adj_up": true
   },
   "verdict": "아니오",
   "reason": "못 미침: pc_up, pc_sig"
  },
  "vjs_rw_contrastive": {
   "arm": "vjs_rw_contrastive",
   "ref": "videorepa",
   "n_pairs": 16,
   "n_joint": 16,
   "n_pc": 16,
   "n_sa": 16,
   "min_pairs": 6,
   "pc_mean_diff": -0.030200958251953125,
   "pc_n_up": 7,
   "pc_n_down": 9,
   "pc_sign_p": 0.803619384765625,
   "sa_mean_diff": -0.01098811998963356,
   "sa_sign_p": 0.803619384765625,
   "pc_adj_method": "regression",
   "pc_adj_n": 16,
   "pc_adj_effect": -0.022390223282032794,
   "pc_adj_p": 0.6484293969899322,
   "checks": {
    "pc_up": false,
    "pc_sig": false,
    "sa_not_down": false,
    "pc_adj_up": false
   },
   "verdict": "아니오",
   "reason": "못 미침: pc_up, pc_sig, sa_not_down, pc_adj_up"
  },
  "vjs_draft": {
   "arm": "vjs_draft",
   "ref": "videorepa",
   "n_pairs": 16,
   "n_joint": 16,
   "n_pc": 16,
   "n_sa": 16,
   "min_pairs": 6,
   "pc_mean_diff": -0.16127395629882812,
   "pc_n_up": 1,
   "pc_n_down": 14,
   "pc_sign_p": 0.0009765625,
   "sa_mean_diff": -0.219352088868618,
   "sa_sign_p": 0.021270751953125,
   "pc_adj_method": "regression",
   "pc_adj_n": 16,
   "pc_adj_effect": -0.23073777320567146,
   "pc_adj_p": 0.008419066609371757,
   "checks": {
    "pc_up": false,
    "pc_sig": true,
    "sa_not_down": false,
    "pc_adj_up": false
   },
   "verdict": "아니오",
   "reason": "못 미침: pc_up, sa_not_down, pc_adj_up"
  }
 },
 "secondary_vs_ref": {
  "aprx_vjs_loss": {
   "videophy2_pc": {
    "name": "VideoPhy-2 PC (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.125,
    "n_up": 4,
    "n_down": 6,
    "sign_p": 0.75390625,
    "adj_effect": 0.026641809686276913,
    "adj_p": 0.9027086829500336
   },
   "videophy2_sa": {
    "name": "VideoPhy-2 SA (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.0625,
    "n_up": 2,
    "n_down": 3,
    "sign_p": 1.0,
    "adj_effect": -0.21711511743117004,
    "adj_p": 0.13507326298485642
   },
   "lpmc_trans": {
    "name": "LPMC translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.0013054041992290877,
    "n_up": 7,
    "n_down": 9,
    "sign_p": 0.803619384765625,
    "adj_effect": -0.006101477151236604,
    "adj_p": 0.010247357362814121
   },
   "pgml_trans": {
    "name": "PGML translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.0032160989940166473,
    "n_up": 8,
    "n_down": 8,
    "sign_p": 1.0,
    "adj_effect": -0.004818388340575951,
    "adj_p": 0.10582723579964706
   },
   "clip_temp": {
    "name": "CLIP Temporal",
    "direction": 1,
    "n": 16,
    "mean_diff": -5.5752694606781006e-05,
    "n_up": 7,
    "n_down": 9,
    "sign_p": 0.803619384765625,
    "adj_effect": 0.00013248759443141344,
    "adj_p": 0.6122862231631885
   },
   "clip_text": {
    "name": "CLIP text score",
    "direction": 1,
    "n": 16,
    "mean_diff": 0.0010560108348727226,
    "n_up": 9,
    "n_down": 7,
    "sign_p": 0.803619384765625,
    "adj_effect": 0.0006574942461318578,
    "adj_p": 0.7738840760872264
   }
  },
  "vjs_rw": {
   "videophy2_pc": {
    "name": "VideoPhy-2 PC (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": 0.0625,
    "n_up": 3,
    "n_down": 2,
    "sign_p": 1.0,
    "adj_effect": 0.05528008911991369,
    "adj_p": 0.7226490342330221
   },
   "videophy2_sa": {
    "name": "VideoPhy-2 SA (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.125,
    "n_up": 1,
    "n_down": 2,
    "sign_p": 1.0,
    "adj_effect": -0.032382353750895404,
    "adj_p": 0.80402327658722
   },
   "lpmc_trans": {
    "name": "LPMC translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.005840603866090532,
    "n_up": 7,
    "n_down": 9,
    "sign_p": 0.803619384765625,
    "adj_effect": -0.0020056117996999157,
    "adj_p": 0.495903858841802
   },
   "pgml_trans": {
    "name": "PGML translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.0031275982037186623,
    "n_up": 6,
    "n_down": 10,
    "sign_p": 0.454498291015625,
    "adj_effect": -0.00248828259784816,
    "adj_p": 0.15857067039162687
   },
   "clip_temp": {
    "name": "CLIP Temporal",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.00016508623957633972,
    "n_up": 6,
    "n_down": 10,
    "sign_p": 0.454498291015625,
    "adj_effect": -0.00025032706169247877,
    "adj_p": 0.02679641458512349
   },
   "clip_text": {
    "name": "CLIP text score",
    "direction": 1,
    "n": 16,
    "mean_diff": 0.0010110056027770042,
    "n_up": 8,
    "n_down": 8,
    "sign_p": 1.0,
    "adj_effect": 0.0008987577788276001,
    "adj_p": 0.7010271784800839
   }
  },
  "vjs_rw_contrastive": {
   "videophy2_pc": {
    "name": "VideoPhy-2 PC (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.0625,
    "n_up": 2,
    "n_down": 3,
    "sign_p": 1.0,
    "adj_effect": -0.0415389192079891,
    "adj_p": 0.7814132824453042
   },
   "videophy2_sa": {
    "name": "VideoPhy-2 SA (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.125,
    "n_up": 2,
    "n_down": 3,
    "sign_p": 1.0,
    "adj_effect": -0.13588579548324792,
    "adj_p": 0.481425929142408
   },
   "lpmc_trans": {
    "name": "LPMC translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.006361509564158041,
    "n_up": 6,
    "n_down": 10,
    "sign_p": 0.454498291015625,
    "adj_effect": -0.008399925506172736,
    "adj_p": 0.0019649207751764523
   },
   "pgml_trans": {
    "name": "PGML translation",
    "direction": -1,
    "n": 16,
    "mean_diff": -0.0017886401619762182,
    "n_up": 7,
    "n_down": 9,
    "sign_p": 0.803619384765625,
    "adj_effect": -0.0025581999557514083,
    "adj_p": 0.24836717098473532
   },
   "clip_temp": {
    "name": "CLIP Temporal",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.00022785738110542297,
    "n_up": 5,
    "n_down": 11,
    "sign_p": 0.210113525390625,
    "adj_effect": -0.0001472330208919934,
    "adj_p": 0.5531553945076417
   },
   "clip_text": {
    "name": "CLIP text score",
    "direction": 1,
    "n": 16,
    "mean_diff": 0.0013200128450989723,
    "n_up": 10,
    "n_down": 6,
    "sign_p": 0.454498291015625,
    "adj_effect": 0.0012152130669293552,
    "adj_p": 0.5587372010813827
   }
  },
  "vjs_draft": {
   "videophy2_pc": {
    "name": "VideoPhy-2 PC (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": 0.5625,
    "n_up": 8,
    "n_down": 0,
    "sign_p": 0.0078125,
    "adj_effect": 0.5406416728645673,
    "adj_p": 0.031836008366844325
   },
   "videophy2_sa": {
    "name": "VideoPhy-2 SA (1–5)",
    "direction": 1,
    "n": 16,
    "mean_diff": -1.4375,
    "n_up": 0,
    "n_down": 11,
    "sign_p": 0.0009765625,
    "adj_effect": -1.7649244967494278,
    "adj_p": 0.0008486325689289359
   },
   "lpmc_trans": {
    "name": "LPMC translation",
    "direction": -1,
    "n": 16,
    "mean_diff": 0.014177062395901885,
    "n_up": 14,
    "n_down": 2,
    "sign_p": 0.004180908203125,
    "adj_effect": 0.0032025876126402127,
    "adj_p": 0.5591447906538085
   },
   "pgml_trans": {
    "name": "PGML translation",
    "direction": -1,
    "n": 16,
    "mean_diff": 0.014992033364251256,
    "n_up": 14,
    "n_down": 2,
    "sign_p": 0.004180908203125,
    "adj_effect": 0.008617794569611474,
    "adj_p": 0.07642197286150121
   },
   "clip_temp": {
    "name": "CLIP Temporal",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.0035600364208221436,
    "n_up": 1,
    "n_down": 15,
    "sign_p": 0.000518798828125,
    "adj_effect": -0.002842899847858257,
    "adj_p": 0.001372398793494461
   },
   "clip_text": {
    "name": "CLIP text score",
    "direction": 1,
    "n": 16,
    "mean_diff": -0.002442937344312668,
    "n_up": 7,
    "n_down": 9,
    "sign_p": 0.803619384765625,
    "adj_effect": 0.0003452649274904153,
    "adj_p": 0.9195530776171037
   }
  }
 },
 "best": {
  "videophy_pc_raw_mean": "vjs_rw",
  "pgml_trans_mean": "base",
  "videophy_pc_vs_base": {
   "arm": "vjs_rw",
   "mean_diff": 0.02571868896484375,
   "n": 16,
   "sign_p": 0.3017578125,
   "adj_effect": 0.03028290226948895,
   "adj_p": 0.5573121930415172
  },
  "pgml_trans_vs_base": {
   "arm": "aprx_vjs_loss",
   "mean_diff": 0.0018207710236310959,
   "n": 16,
   "sign_p": 0.454498291015625,
   "adj_effect": 0.0008605717292081866,
   "adj_p": 0.6141765402941943
  },
  "videophy_pc_vs_videorepa": {
   "arm": "vjs_rw",
   "mean_diff": 0.025157928466796875,
   "n": 16,
   "sign_p": 1.0,
   "adj_effect": 0.034813565113375335,
   "adj_p": 0.4172296957609767
  },
  "pgml_trans_vs_videorepa": {
   "arm": "aprx_vjs_loss",
   "mean_diff": -0.0032160989940166473,
   "n": 16,
   "sign_p": 1.0,
   "adj_effect": -0.004818388340575951,
   "adj_p": 0.10582723579964706
  }
 }
}
- GPU-h: 2.54
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B13: WMReward baseline (BoN) — WMReward V-JEPA 2 surprise Best-of-N arm (B9 평가 틀, 재학습 없음) — 2026-11-17T04:25:36Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = slot 모두 후보 N 개 surprise 유한, 선택·VideoPhy·VideoPhy-2·정확 VJS·b5 지표 완료 (비교 판정은 b9_table, 기준 videorepa)
- 값: null
- GPU-h: 2.52
- 결과: `workdir/online/physical_aware/B13/eval/B13.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T05:00:20Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 0.62
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-17T05:40:15Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 예 = VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 arm − videorepa (SOTA baseline VideoREPA, 같은 data·step·seed·평가) 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 그 arm 판단 불가); − base·− baseline 은 2 차 줄
- 값: null
- GPU-h: 0.00
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B9: LoRA loss 비교 — loss 만 바꾼 LoRA arm 들의 VD 물리 타당성 (VideoPhy·VideoPhy-2·정확 VJS·u_mag) — 2026-11-17T05:58:19Z — 실패
- 결론: rw 학습 clip 정확 VJS 실패
- 판정 기준: 예 = VJS loss arm (aprx_vjs_loss·vjs_rw·vjs_rw_contrastive·vjs_draft) 중 하나라도 arm − videorepa (SOTA baseline VideoREPA, 같은 data·step·seed·평가) 의 VideoPhy PC 원점수 (0–1) 짝 차이 평균 > 0, 오른 짝 > 내린 짝 (부호 p<0.05), SA 원점수 짝 차이 평균 ≥ 0, u_mag 회귀 보정 PC 효과 > 0 (PC·SA 둘 다 유효한 공통 짝 < 6 또는 보정 식별 불가면 그 arm 판단 불가); − base·− baseline 은 2 차 줄
- 값: null
- GPU-h: 0.30
- 결과: `workdir/online/physical_aware/B9/eval/B9.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T06:20:38Z — 실패
- 결론: pgml_trans_loss LoRA 학습 실패 (같은 명령으로 resume.pt 에서 이어서)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 0.82
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [online] B13: WMReward baseline (BoN) — WMReward V-JEPA 2 surprise Best-of-N arm (B9 평가 틀, 재학습 없음) — 2026-11-17T06:23:12Z — 예
- 결론: slot 16 × 후보 4: 고른 후보 {'0': 5, '1': 6, '2': 0, '3': 5}, surprise 평균 고른 0.3915 vs 후보0 0.4046; 후보0 vs baseline latent {'n': 16, 'n_equal': 16, 'max_abs_diff': 0.0, 'missing': 0}; VideoPhy SA 0.048 (n 16) PC 0.324 (n 16), VideoPhy-2 SA 2.312 (n 16) PC 4.750 (n 16) | 표 workdir/online/physical_aware/B9/gen256x448x17_nfe20_eval8x2_train256x448x17_clips8_steps40_seed0_h2fa6ab7c/eval_vs_videorepa/B9_table.*
- 판정 기준: 예 = slot 모두 후보 N 개 surprise 유한, 선택·VideoPhy·VideoPhy-2·정확 VJS·b5 지표 완료 (비교 판정은 b9_table, 기준 videorepa)
- 값: {
 "n_slots": 16,
 "n_cand": 4,
 "chosen_k_counts": {
  "0": 5,
  "1": 6,
  "2": 0,
  "3": 5
 },
 "mean_chosen_surprise": 0.39149316027760506,
 "mean_c0_surprise": 0.4045518599450588,
 "select": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
 "c0_vs_ref": {
  "n": 16,
  "n_equal": 16,
  "max_abs_diff": 0.0,
  "missing": 0
 }
}
- GPU-h: 1.95
- 결과: `workdir/online/physical_aware/B13/eval/B13.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 생성 → VideoPhy·VideoPhy-2 (작가 영상과 같은 prompt 비교) — 2026-11-17T06:26:40Z — 표 작성
- 결론: arm CogVideoX-5B (ours-generated) n 1 VideoPhy SA ↑ 0.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 100.0 VideoPhy-2 PC ↑ 100.0; arm CogVideoX-5B (authors' videos) n 1 VideoPhy SA ↑ 100.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 100.0 VideoPhy-2 PC ↑ 100.0; arm VideoREPA-5B_released (ours-generated) n 1 VideoPhy SA ↑ 0.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 100.0 VideoPhy-2 PC ↑ 100.0; arm VideoREPA-5B_released (authors' videos) n 1 VideoPhy SA ↑ 0.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 100.0 VideoPhy-2 PC ↑ 100.0 (VideoPhy-2 는 VideoPhy prompt 로 매긴 참고 값)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.92
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42/eval/B15.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 생성 → VideoPhy·VideoPhy-2 (작가 영상과 같은 prompt 비교) — 2026-11-17T06:54:49Z — 중단
- 결론: gen_CogVideoX-5B: 신호로 멈춤 (같은 명령으로 이어서)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.06
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42/eval/B15.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T08:00:47Z — 실패
- 결론: loss gate 계산 실패
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 0.56
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (288×432×25) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님) — 2026-11-17T08:06:11Z — 표 작성
- 결론: arm CogVideoX-5B (ours-generated) n 10 VideoPhy SA ↑ 30.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 40.0 VideoPhy-2 PC ↑ 90.0; arm CogVideoX-5B (authors' videos) n 10 VideoPhy SA ↑ 90.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 80.0 VideoPhy-2 PC ↑ 90.0; arm VideoREPA-5B_released (ours-generated) n 10 VideoPhy SA ↑ 10.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 30.0 VideoPhy-2 PC ↑ 100.0; arm VideoREPA-5B_released (authors' videos) n 10 VideoPhy SA ↑ 100.0 VideoPhy PC ↑ 20.0 VideoPhy-2 SA ↑ 80.0 VideoPhy-2 PC ↑ 90.0 (VideoPhy-2 는 VideoPhy prompt 로 매긴 참고 값)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.67
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42_288x432x25/eval/B15.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (480×720×49) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님) — 2026-11-17T09:53:19Z — 중단
- 결론: 신호를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.02
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42_480x720x49/eval/B15.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (384×576×25) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님) — 2026-11-17T10:17:02Z — 중단
- 결론: 신호를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.40
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42_384x576x25/eval/B15.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (480×720×25) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님) — 2026-11-17T10:24:37Z — 중단
- 결론: 신호를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.12
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42_480x720x25/eval/B15.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T10:45:21Z — 표 작성
- 결론: arm baseline n 10 VideoPhy SA ↑ 0.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 0.0 VideoPhy-2 PC ↑ 90.0; arm base n 10 VideoPhy SA ↑ 60.0 VideoPhy PC ↑ 50.0 VideoPhy-2 SA ↑ 70.0 VideoPhy-2 PC ↑ 80.0; arm VideoREPA n 10 VideoPhy SA ↑ 40.0 VideoPhy PC ↑ 40.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm ours (aprx_vjs) n 10 VideoPhy SA ↑ 50.0 VideoPhy PC ↑ 20.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm ours (vjs_rw) n 10 VideoPhy SA ↑ 30.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 50.0 VideoPhy-2 PC ↑ 90.0; arm ours (vjs_rw_contrastive) n 10 VideoPhy SA ↑ 20.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 80.0; arm PGML n 10 VideoPhy SA ↑ 50.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 80.0; arm PGML-trans n 10 VideoPhy SA ↑ 50.0 VideoPhy PC ↑ 20.0 VideoPhy-2 SA ↑ 70.0 VideoPhy-2 PC ↑ 80.0; arm ours (lpmc_trans) n 10 VideoPhy SA ↑ 40.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 80.0
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 1.30
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [online] B15: VideoREPA 바탕 모델 공식 재현 — CogVideoX-5B · VideoREPA-5B (공개 LoRA) 공식 inference 설정, online 은 해상도 축소 (384×576×25) → VideoPhy·VideoPhy-2 (작가 영상 480×720×49 는 참고 비교, 해상도가 달라 재현 판정 아님) — 2026-11-17T10:48:54Z — 표 작성
- 결론: arm CogVideoX-5B (ours-generated) n 10 VideoPhy SA ↑ 70.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 50.0 VideoPhy-2 PC ↑ 70.0; arm CogVideoX-5B (authors' videos) n 10 VideoPhy SA ↑ 90.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 80.0 VideoPhy-2 PC ↑ 90.0; arm VideoREPA-5B_released (ours-generated) n 10 VideoPhy SA ↑ 60.0 VideoPhy PC ↑ 10.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm VideoREPA-5B_released (authors' videos) n 10 VideoPhy SA ↑ 100.0 VideoPhy PC ↑ 20.0 VideoPhy-2 SA ↑ 80.0 VideoPhy-2 PC ↑ 90.0 (VideoPhy-2 는 VideoPhy prompt 로 매긴 참고 값)
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %, 참고)
- wall-h (이번 실행, lock 대기 포함): 0.40
- 결과: `workdir/main_results/CogVideoX-5b/physical_aware/videophy/vp10_seed42_384x576x25/eval/B15.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T11:13:10Z — 실패
- 결론: pgml_loss 평가 생성 실패
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 0.27
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [online] B14: motion loss LoRA (PGML·LPMC) — L_FM + λ·motion loss (PGML full·PGML trans·LPMC trans) LoRA 의 VideoPhy SA·PC (B2c 조건) — 2026-11-17T12:33:20Z — 표 작성
- 결론: arm baseline n 10 VideoPhy SA ↑ 0.0 VideoPhy PC ↑ 0.0 VideoPhy-2 SA ↑ 0.0 VideoPhy-2 PC ↑ 90.0; arm base n 10 VideoPhy SA ↑ 60.0 VideoPhy PC ↑ 50.0 VideoPhy-2 SA ↑ 70.0 VideoPhy-2 PC ↑ 80.0; arm VideoREPA n 10 VideoPhy SA ↑ 40.0 VideoPhy PC ↑ 40.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm ours (aprx_vjs) n 10 VideoPhy SA ↑ 50.0 VideoPhy PC ↑ 20.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm ours (vjs_rw) n 10 VideoPhy SA ↑ 30.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 50.0 VideoPhy-2 PC ↑ 90.0; arm ours (vjs_rw_contrastive) n 10 VideoPhy SA ↑ 20.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 80.0; arm PGML n 10 VideoPhy SA ↑ 40.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 50.0 VideoPhy-2 PC ↑ 80.0; arm PGML-trans n 10 VideoPhy SA ↑ 40.0 VideoPhy PC ↑ 40.0 VideoPhy-2 SA ↑ 60.0 VideoPhy-2 PC ↑ 70.0; arm ours (lpmc_trans) n 10 VideoPhy SA ↑ 20.0 VideoPhy PC ↑ 30.0 VideoPhy-2 SA ↑ 50.0 VideoPhy-2 PC ↑ 80.0
- 판정 기준: 표만 (VideoREPA 표 4 열): VideoPhy SA·PC (≥0.5 %), VideoPhy-2 SA·PC (≥4 %); 생성 전 motion 항 감소 gate (d)
- 값: null
- GPU-h: 0.54
- 결과: `workdir/online/physical_aware/B14/eval/B14.json`

## [exp_add] B17_probe: 고정 probe LoRA 전·후 loss — 고정 probe (학습 clip 8 × σ 8 × noise 2) 의 L_FM·motion 항: Wan2.2 (LoRA 없음) → 각 LoRA — 2026-11-17T20:15:56Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 표만: arm 마다 probe L_FM ↓ before → after (Δ, %), motion arm 은 motion 항 ↓ 도
- 값: null
- GPU-h: 0.03
- 결과: `workdir/exp_add/physical_aware/B17_probe/eval/B17_probe.json`

## [exp_add] B17_probe: 고정 probe LoRA 전·후 loss — 고정 probe (학습 clip 8 × σ 8 × noise 2) 의 L_FM·motion 항: Wan2.2 (LoRA 없음) → 각 LoRA — 2026-11-17T20:19:21Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 표만: arm 마다 probe L_FM ↓ before → after (Δ, %), motion arm 은 motion 항 ↓ 도
- 값: null
- GPU-h: 0.05
- 결과: `workdir/exp_add/physical_aware/B17_probe/eval/B17_probe.json`

## [exp_add] B17_probe: 고정 probe LoRA 전·후 loss — 고정 probe (학습 clip 8 × σ 8 × noise 2) 의 L_FM·motion 항: Wan2.2 (LoRA 없음) → 각 LoRA — 2026-11-17T20:39:52Z — 중단
- 결론: 신호를 받아 멈춤
- 판정 기준: 표만: arm 마다 probe L_FM ↓ before → after (Δ, %), motion arm 은 motion 항 ↓ 도
- 값: null
- GPU-h: 0.34
- 결과: `workdir/exp_add/physical_aware/B17_probe/eval/B17_probe.json`

## [exp_add] B17_probe: 고정 probe LoRA 전·후 loss — 고정 probe (학습 clip 8 × σ 8 × noise 2) 의 L_FM·motion 항: Wan2.2 (LoRA 없음) → 각 LoRA — 2026-11-17T21:12:51Z — 표 작성
- 결론: L_FM 내려감 11/12 arm; base [lr=1e-4] L_FM 0.59395→0.36583 (-38.41%); VideoREPA [coef=0.5, lr=1e-4] L_FM 0.59395→0.36482 (-38.58%); PGML [λ0=0.01 (sched), lr=5e-5] L_FM 0.59395→0.38101 (-35.85%), motion 0.39748→0.38796 (-2.40%); PGML [λ0=0.1 (sched), lr=1e-4] L_FM 0.59395→0.36260 (-38.95%), motion 0.39748→0.38926 (-2.07%); PGML-trans [λ0=0.01 (sched), lr=5e-5] L_FM 0.59395→0.37942 (-36.12%), motion 0.72909→0.7045 (-3.37%); PGML-trans [λ0=0.1 (sched), lr=1e-4] L_FM 0.59395→0.36197 (-39.06%), motion 0.72909→0.69608 (-4.53%); ours (aprx_vjs) [λ0=0.1 (gradnorm), lr=1e-4] L_FM 0.59395→0.36335 (-38.82%); ours (vjs_rw) [lr=1e-4] L_FM 0.59395→0.37255 (-37.28%); ours (vjs_rw_contrastive) [lr=1e-4] L_FM 0.59395→0.36431 (-38.66%); ours (vjs_draft) [lr=1e-4] L_FM 0.59395→0.61771 (+4.00%); ours (lpmc_trans) [λ0=0.01 (sched), lr=5e-5] L_FM 0.59395→0.37959 (-36.09%), motion 0.079353→0.065189 (-17.85%); ours (lpmc_trans) [λ0=0.1 (sched), lr=1e-4] L_FM 0.59395→0.36175 (-39.09%), motion 0.079353→0.059548 (-24.96%)
- 판정 기준: 표만: arm 마다 probe L_FM ↓ before → after (Δ, %), motion arm 은 motion 항 ↓ 도
- 값: null
- GPU-h: 0.55
- 결과: `workdir/exp_add/physical_aware/B17_probe/eval/B17_probe.json`

## [online] B20: 생성 영상 VJS 측정·상하위 선별 — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-19T16:05:43Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: null
- GPU-h: 0.13
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20/eval/B20.json`

## [online] B20: 생성 영상 VJS 측정·상하위 선별 — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-19T16:20:53Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: null
- GPU-h: 0.25
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20/eval/B20.json`

## [online] B20: 생성 영상 VJS 측정·상하위 선별 — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-20T04:41:19Z — 예
- 결론: 구축 완료 | prompt 2 × 영상 16 순위, 상위·하위 2 개씩 | p00: VJS -421.98±305.20 (상위−하위 754.87); p01: VJS 262.38±368.54 (상위−하위 948.23)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: {
 "definition": "prompt 마다 sign·VJS 내림차순 순위 (같은 값은 seed 오름차순); 상위 k = 순위 1..k, 하위 k = 순위 n−k+1..n; 2k > n 이면 멈춤; VJS 가 빠진 영상이 있으면 목록을 쓰지 않음 (exit 3)",
 "k": 2,
 "vjs_sign": 1,
 "n_prompts": 2,
 "n_videos": 16,
 "per_prompt": {
  "p00": {
   "n": 8,
   "mean": -421.9842891693115,
   "std": 305.1969749540294,
   "min": -776.5428466796875,
   "max": 249.21681213378906,
   "top_minus_bottom": 754.8700637817383
  },
  "p01": {
   "n": 8,
   "mean": 262.3799295425415,
   "std": 368.5386932555712,
   "min": -415.26654052734375,
   "max": 833.8917236328125,
   "top_minus_bottom": 948.2269515991211
  }
 },
 "list": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first2/gen/list.csv",
 "vjs": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first2/vjs"
}
- GPU-h: 0.16
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20/eval/B20.json`

## [online] B21: VJS 와 PC·WMReward 상관 — B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차) — 2026-11-20T04:45:28Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 (offline) = PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05; online 은 판정 안 함
- 값: null
- GPU-h: 0.06
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B21/eval/B21.json`

## [online] B21: VJS 와 PC·WMReward 상관 — B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차) — 2026-11-20T04:50:03Z — 판정 안 함
- 결론: videophy_pc: ρ(prompt 안) 0.436 (순열 p 0.111), ρ(전체) 0.177, 상위−하위 0.0977 (MWU p 0.146) | wmreward: ρ(prompt 안) -0.381 (순열 p 0.16), ρ(전체) -0.609, 상위−하위 -0.0156 (MWU p 0.886) | videophy2_pc: ρ(prompt 안) -0.486 (순열 p 0.0679), ρ(전체) -0.595, 상위−하위 -0.5 (MWU p 0.181) | videophy_sa: ρ(prompt 안) 0.333 (순열 p 0.231), ρ(전체) 0.387, 상위−하위 0.00225 (MWU p 0.343)
- 판정 기준: 예 (offline) = PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05; online 은 판정 안 함
- 값: {
 "definition": "VJS 클수록 타당, WMReward reward = −surprise; 판정 지표 = prompt 안 Spearman ρ 평균 + seed 묶음 순열 검정 (양쪽); 상위−하위 = b20 group top·bottom 평균 차 + seed 묶음 순열 p (MWU 는 참고); 판정 (offline) 예 = PC ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05",
 "n_perm": 1000,
 "seed": 0,
 "evaluators": {
  "videophy_pc": {
   "n_videos": 16,
   "n_missing": 0,
   "rho_within_mean": 0.4361613609456466,
   "rho_within_perm_p": 0.1108891108891109,
   "n_prompts_rho": 2,
   "rho_within": {
    "p00": 0.3903600291794133,
    "p01": 0.4819626927118799
   },
   "rho_pooled": 0.17669716764983037,
   "top_bottom": {
    "n_top": 4,
    "n_bottom": 4,
    "mean_top": 0.268310546875,
    "mean_bottom": 0.170654296875,
    "diff": 0.09765625,
    "mwu_p": 0.14648918393520854,
    "perm_p": 0.06993006993006994,
    "prompt_sign": {
     "pos": 2,
     "neg": 0,
     "zero": 0
    }
   }
  },
  "videophy_sa": {
   "n_videos": 16,
   "n_missing": 0,
   "rho_within_mean": 0.3331890279202983,
   "rho_within_perm_p": 0.23076923076923078,
   "n_prompts_rho": 2,
   "rho_within": {
    "p00": -0.024098134635593994,
    "p01": 0.6904761904761906
   },
   "rho_pooled": 0.38733473523498474,
   "top_bottom": {
    "n_top": 4,
    "n_bottom": 4,
    "mean_top": 0.0023571252822875977,
    "mean_bottom": 0.00010505318641662598,
    "diff": 0.0022520720958709717,
    "mwu_p": 0.34285714285714286,
    "perm_p": 0.1008991008991009,
    "prompt_sign": {
     "pos": 2,
     "neg": 0,
     "zero": 0
    }
   }
  },
  "videophy2_pc": {
   "n_videos": 16,
   "n_missing": 0,
   "rho_within_mean": -0.48587779403146675,
   "rho_within_perm_p": 0.06793206793206794,
   "n_prompts_rho": 2,
   "rho_within": {
    "p00": -0.5773502691896257,
    "p01": -0.39440531887330776
   },
   "rho_pooled": -0.594913076530892,
   "top_bottom": {
    "n_top": 4,
    "n_bottom": 4,
    "mean_top": 4.5,
    "mean_bottom": 5.0,
    "diff": -0.5,
    "mwu_p": 0.1813582759043133,
    "perm_p": 0.24775224775224775,
    "prompt_sign": {
     "pos": 0,
     "neg": 2,
     "zero": 0
    }
   }
  },
  "wmreward": {
   "n_videos": 16,
   "n_missing": 0,
   "rho_within_mean": -0.380952380952381,
   "rho_within_perm_p": 0.15984015984015984,
   "n_prompts_rho": 2,
   "rho_within": {
    "p00": 0.09523809523809526,
    "p01": -0.8571428571428572
   },
   "rho_pooled": -0.6088235294117647,
   "top_bottom": {
    "n_top": 4,
    "n_bottom": 4,
    "mean_top": -0.4290215075016022,
    "mean_bottom": -0.4134555011987686,
    "diff": -0.015566006302833557,
    "mwu_p": 0.8857142857142857,
    "perm_p": 0.13886113886113885,
    "prompt_sign": {
     "pos": 1,
     "neg": 1,
     "zero": 0
    }
   }
  }
 },
 "verdict": {
  "verdict": "판정 안 함",
  "reason": "online 은 code 확인용 (판정은 offline 본 실험)"
 },
 "inputs": {
  "ranks": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/vjs/first2/b20_ranks.csv",
  "videophy": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy/first2/videophy_per_video.csv",
  "videophy2": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy2/first2/videophy2_per_video.csv",
  "wmreward": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first2/wmreward/scores.jsonl"
 }
}
- GPU-h: 0.07
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B21/eval/B21.json`

## [online] B28: GRPO 용 VJS triplet DB — B20 영상의 같은 prompt 안 VJS triplet (margin·u_mag 맞춤) + VideoPhy PC 라벨 일치율 — 2026-11-20T04:50:35Z — 예
- 결론: DB 구축 | all 56 짝 (PC 일치 34/51 = 0.667, 순열 p 0.156, 이항 p (참고) 0.024) → margin 44 짝 (PC 일치 26/40 = 0.650, 순열 p 0.260, 이항 p (참고) 0.081) → margin_umag 8 짝 (PC 일치 5/6 = 0.833, 순열 p 0.179, 이항 p (참고) 0.219)
- 판정 기준: 구축 예 = DB·요약 파일이 만들어짐; 단계별 짝 수·PC 일치율을 결과로 적음 (판정 아님)
- 값: {
 "definition": "짝 = 같은 prompt C(n,2), chosen = VJS 큰 쪽 (같으면 버림); margin: |ΔVJS| > margin_std·σ_p (prompt 안 VJS 표준편차); u_mag 맞춤: |Δu| ≤ umag_rel·평균 u; PC 라벨 일치율은 동점 빼고, 이항 양쪽 H0 0.5",
 "margin_std": 0.5,
 "umag_rel": 0.2,
 "n_videos": 16,
 "n_prompts": 2,
 "n_perm": 1000,
 "stages": {
  "all": {
   "n_pairs": 56,
   "agree": 34,
   "disagree": 17,
   "tie": 5,
   "missing_pc": 0,
   "rate": 0.6666666666666666,
   "binom_p": 0.024092907698449295,
   "perm_p": 0.15584415584415584
  },
  "margin": {
   "n_pairs": 44,
   "agree": 26,
   "disagree": 14,
   "tie": 4,
   "missing_pc": 0,
   "rate": 0.65,
   "binom_p": 0.0806904677519924,
   "perm_p": 0.2597402597402597
  },
  "margin_umag": {
   "n_pairs": 8,
   "agree": 5,
   "disagree": 1,
   "tie": 2,
   "missing_pc": 0,
   "rate": 0.8333333333333334,
   "binom_p": 0.21875,
   "perm_p": 0.17882117882117882
  }
 },
 "db_per_prompt": {
  "p00": 4,
  "p01": 4
 },
 "videophy": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy/first2/videophy_per_video.csv"
}
- GPU-h: 0.00
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B28/eval/B28.json`

## [online] B28: GRPO 용 VJS triplet DB — B20 영상의 같은 prompt 안 VJS triplet (margin·u_mag 맞춤) + VideoPhy PC 라벨 일치율 — 2026-11-20T04:51:06Z — 예
- 결론: DB 구축 | all 56 짝 (PC 일치 34/51 = 0.667, 순열 p 0.156, 이항 p (참고) 0.024) → margin 44 짝 (PC 일치 26/40 = 0.650, 순열 p 0.260, 이항 p (참고) 0.081) → margin_umag 8 짝 (PC 일치 5/6 = 0.833, 순열 p 0.179, 이항 p (참고) 0.219)
- 판정 기준: 구축 예 = DB·요약 파일이 만들어짐; 단계별 짝 수·PC 일치율을 결과로 적음 (판정 아님)
- 값: {
 "definition": "짝 = 같은 prompt C(n,2), chosen = VJS 큰 쪽 (같으면 버림); margin: |ΔVJS| > margin_std·σ_p (prompt 안 VJS 표준편차); u_mag 맞춤: |Δu| ≤ umag_rel·평균 u; PC 라벨 일치율은 동점 빼고, 이항 양쪽 H0 0.5",
 "margin_std": 0.5,
 "umag_rel": 0.2,
 "n_videos": 16,
 "n_prompts": 2,
 "n_perm": 1000,
 "stages": {
  "all": {
   "n_pairs": 56,
   "agree": 34,
   "disagree": 17,
   "tie": 5,
   "missing_pc": 0,
   "rate": 0.6666666666666666,
   "binom_p": 0.024092907698449295,
   "perm_p": 0.15584415584415584
  },
  "margin": {
   "n_pairs": 44,
   "agree": 26,
   "disagree": 14,
   "tie": 4,
   "missing_pc": 0,
   "rate": 0.65,
   "binom_p": 0.0806904677519924,
   "perm_p": 0.2597402597402597
  },
  "margin_umag": {
   "n_pairs": 8,
   "agree": 5,
   "disagree": 1,
   "tie": 2,
   "missing_pc": 0,
   "rate": 0.8333333333333334,
   "binom_p": 0.21875,
   "perm_p": 0.17882117882117882
  }
 },
 "db_per_prompt": {
  "p00": 4,
  "p01": 4
 },
 "videophy": "/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy/first2/videophy_per_video.csv"
}
- GPU-h: 0.00
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B28/eval/B28.json`

## [online] B24: WMReward 재현·VJS reward 교체 — 같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC — 2026-11-20T05:10:09Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: online 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음 (구축); 비교 판정은 offline
- 값: null
- GPU-h: 0.31
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B24/eval/B24.json`

## [online] B24: WMReward 재현·VJS reward 교체 — 같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC — 2026-11-20T05:46:53Z — 예
- 결론: 구축 완료 (판정은 offline 본 실험) | base: PC 0.000 SA 0.000 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.415, VJS -378.718 | wmreward: PC 0.000 SA 0.250 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.408, VJS -230.988 | vjs: PC 0.000 SA 0.000 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.418, VJS 2.516
- 판정 기준: online 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음 (구축); 비교 판정은 offline
- 값: {
 "arms": {
  "base": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.0,
   "pc_raw_mean": 0.190673828125,
   "sa_raw_mean": 0.00016203522682189941,
   "surprise": 0.4148932844400406,
   "vjs": -378.7184600830078,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    4,
    0
   ]
  },
  "wmreward": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.25,
   "pc_raw_mean": 0.2705078125,
   "sa_raw_mean": 0.18864291906356812,
   "surprise": 0.4080508053302765,
   "vjs": -230.98846626281738,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.079833984375,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    3,
    1,
    0
   ],
   "sa_minus_base": 0.25,
   "sa_raw_minus_base": 0.18848088383674622,
   "sa_win_tie_loss_vs_base": [
    1,
    3,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    2,
    2,
    0
   ]
  },
  "vjs": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.0,
   "pc_raw_mean": 0.206787109375,
   "sa_raw_mean": 0.0007110238075256348,
   "surprise": 0.4175388664007187,
   "vjs": 2.515869140625,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.01611328125,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    2,
    0,
    2
   ],
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0005489885807037354,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    2,
    1,
    1
   ]
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first"
 }
}
- GPU-h: 0.61
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B24/eval/B24.json`

## [online] B26: VJS 저VRAM 근사 — 정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 IntPhys 2 짝에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하? — 2026-11-20T05:50:23Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (batch 1 = B7 online 과 같음, 같은 GPU, 공통 video 평균); 목록이 빠지면 판단 불가; verdict = 어떤 arm 이 예
- 값: null
- GPU-h: 0.05
- 결과: `workdir/_analysis/physical_aware/B26/eval/B26.json`

## [online] B26: VJS 저VRAM 근사 — 정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 IntPhys 2 짝에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하? — 2026-11-20T06:10:41Z — 중단
- 결론: measure: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)
- 판정 기준: arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (batch 1 = B7 online 과 같음, 같은 GPU, 공통 video 평균); 목록이 빠지면 판단 불가; verdict = 어떤 arm 이 예
- 값: null
- GPU-h: 0.33
- 결과: `workdir/_analysis/physical_aware/B26/eval/B26.json`

## [online] B26: VJS 저VRAM 근사 — 정밀도·입력 해상도·jac chunk 만 바꾼 VJS 가 B7 IntPhys 2 짝에서 정확과 같은 짝 판정 + VRAM·시간 절반 이하? — 2026-11-20T06:47:58Z — 중단
- 결론: measure: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)
- 판정 기준: arm 마다 예 = 짝 방향 정확 일치 ≥ 0.8, peak VRAM ≤ 0.5×정확, 시간 ≤ 0.5×정확 (batch 1 = B7 online 과 같음, 같은 GPU, 공통 video 평균); 목록이 빠지면 판단 불가; verdict = 어떤 arm 이 예
- 값: null
- GPU-h: 0.11
- 결과: `workdir/_analysis/physical_aware/B26/eval/B26.json`

## [online] leading_sgv_orders_like_pc: VJS leading singular value 분석 (leading_sgv_orders_like_pc) — PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2) — 2026-11-23T11:37:38Z — 중단
- 결론: vjs_openvid: GPU 를 다른 작업에 양보 (exit 75; 같은 명령으로 이어서)
- 판정 기준: 구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 0.23
- 결과: `workdir/_analysis/physical_aware/leading_sgv_orders_like_pc/eval/leading_sgv_orders_like_pc.json`

## [online] _gen_rank_stage: 생성 영상 VJS 측정·상하위 선별 (B20) — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-23T11:38:44Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: null
- GPU-h: 0.25
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20/eval/B20.json`

## [online] leading_sgv_orders_like_pc_fullcfg: VJS leading singular value 분석 (본 config) (leading_sgv_orders_like_pc_fullcfg) — PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2) — 2026-11-23T13:40:10Z — 완료
- 결론: openvid full_vjs τ_b 0.0222; openvid approx_top1 τ_b 0.111; openvid approx_top2 τ_b 0.111; openvid approx_top4 τ_b 0.111; openvid approx_top8 τ_b -0.0222; openvid approx_top16 τ_b -0.0222; openvid approx_top32 τ_b -0.0667; openvid approx_top64 τ_b -0.0667; openvid approx_top128 τ_b -0.0222; openvid approx_top256 τ_b -0.0222; openvid approx_top512 τ_b -0.0667; intphys2 full_vjs τ_b -0.244; intphys2 approx_top1 τ_b 0.111; intphys2 approx_top2 τ_b -0.0222; intphys2 approx_top4 τ_b -0.0667; intphys2 approx_top8 τ_b -0.111; intphys2 approx_top16 τ_b -0.0667; intphys2 approx_top32 τ_b -0.0667; intphys2 approx_top64 τ_b -0.156; intphys2 approx_top128 τ_b -0.244; intphys2 approx_top256 τ_b -0.156; intphys2 approx_top512 τ_b -0.244; 
- 판정 기준: 구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 1.52
- 결과: `workdir/_analysis/physical_aware/leading_sgv_orders_like_pc_fullcfg/eval/leading_sgv_orders_like_pc_fullcfg.json`

## [online] _gen_rank_stage_fullcfg: 생성 영상 VJS 측정·상하위 선별 (본 config) (B20_fullcfg) — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-23T22:04:55Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: null
- GPU-h: 9.94
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20_fullcfg/eval/B20_fullcfg.json`

## [online] _gen_rank_stage_fullcfg: 생성 영상 VJS 측정·상하위 선별 (본 config) (B20_fullcfg) — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-24T04:46:37Z — 예
- 결론: 구축 완료 | prompt 1 × 영상 100 순위, 상위·하위 10 개씩 | p00: VJS 407.91±336.28 (상위−하위 1148.43)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: {
 "definition": "prompt 마다 sign·VJS 내림차순 순위 (같은 값은 seed 오름차순); 상위 k = 순위 1..k, 하위 k = 순위 n−k+1..n; 2k > n 이면 멈춤; VJS 가 빠진 영상이 있으면 목록을 쓰지 않음 (exit 3)",
 "k": 10,
 "vjs_sign": 1,
 "n_prompts": 1,
 "n_videos": 100,
 "per_prompt": {
  "p00": {
   "n": 100,
   "mean": 407.91189712524414,
   "std": 336.27795395216344,
   "min": -410.4119873046875,
   "max": 1210.7847900390625,
   "top_minus_bottom": 1148.4349639892578
  }
 },
 "list": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first1/gen/list.csv",
 "vjs": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first1/vjs"
}
- GPU-h: 6.69
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20_fullcfg/eval/B20_fullcfg.json`

## [online] _rank_corr_stage_fullcfg: VJS 와 PC·WMReward 상관 (본 config) (B21_fullcfg) — B20 영상에서 정확 VJS 순위 대 VideoPhy PC·WMReward reward (prompt 안 Spearman, 상위·하위 차) — 2026-11-24T05:16:42Z — 판정 안 함
- 결론: videophy_pc: ρ(prompt 안) 0.121 (순열 p 0.232), ρ(전체) 0.121, 상위−하위 0.0181 (MWU p 0.568) | wmreward: ρ(prompt 안) 0.018 (순열 p 0.857), ρ(전체) 0.018, 상위−하위 -0.00524 (MWU p 0.473) | videophy2_pc: ρ(prompt 안) -0.0436 (순열 p 0.667), ρ(전체) -0.0436, 상위−하위 -0.1 (MWU p 0.786) | videophy_sa: ρ(prompt 안) 0.0322 (순열 p 0.751), ρ(전체) 0.0322, 상위−하위 0.0698 (MWU p 0.495)
- 판정 기준: 표로 판단 (online 몸통은 판정 안 함): PC prompt 안 ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05
- 값: {
 "definition": "VJS 클수록 타당, WMReward reward = −surprise; 판정 지표 = prompt 안 Spearman ρ 평균 + seed 묶음 순열 검정 (양쪽); 상위−하위 = b20 group top·bottom 평균 차 + seed 묶음 순열 p (MWU 는 참고); 판정 (offline) 예 = PC ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, 그 순열 p < 0.05",
 "n_perm": 10000,
 "seed": 0,
 "evaluators": {
  "videophy_pc": {
   "n_videos": 100,
   "n_missing": 0,
   "rho_within_mean": 0.12083124465040677,
   "rho_within_perm_p": 0.23197680231976803,
   "n_prompts_rho": 1,
   "rho_within": {
    "p00": 0.12083124465040677
   },
   "rho_pooled": 0.12083124465040677,
   "top_bottom": {
    "n_top": 10,
    "n_bottom": 10,
    "mean_top": 0.435498046875,
    "mean_bottom": 0.4173828125,
    "diff": 0.01811523437500001,
    "mwu_p": 0.5684145695779503,
    "perm_p": 0.8092190780921907,
    "prompt_sign": {
     "pos": 1,
     "neg": 0,
     "zero": 0
    }
   }
  },
  "videophy_sa": {
   "n_videos": 100,
   "n_missing": 0,
   "rho_within_mean": 0.03215989953191106,
   "rho_within_perm_p": 0.7508249175082492,
   "n_prompts_rho": 1,
   "rho_within": {
    "p00": 0.03215989953191106
   },
   "rho_pooled": 0.03215989953191106,
   "top_bottom": {
    "n_top": 10,
    "n_bottom": 10,
    "mean_top": 0.65625,
    "mean_bottom": 0.58642578125,
    "diff": 0.06982421875,
    "mwu_p": 0.49482822787670633,
    "perm_p": 0.38246175382461756,
    "prompt_sign": {
     "pos": 1,
     "neg": 0,
     "zero": 0
    }
   }
  },
  "videophy2_pc": {
   "n_videos": 100,
   "n_missing": 0,
   "rho_within_mean": -0.04355674466062523,
   "rho_within_perm_p": 0.6673332666733327,
   "n_prompts_rho": 1,
   "rho_within": {
    "p00": -0.04355674466062523
   },
   "rho_pooled": -0.04355674466062523,
   "top_bottom": {
    "n_top": 10,
    "n_bottom": 10,
    "mean_top": 4.2,
    "mean_bottom": 4.3,
    "diff": -0.09999999999999964,
    "mwu_p": 0.7863507532043057,
    "perm_p": 0.7953204679532047,
    "prompt_sign": {
     "pos": 0,
     "neg": 1,
     "zero": 0
    }
   }
  },
  "wmreward": {
   "n_videos": 100,
   "n_missing": 0,
   "rho_within_mean": 0.01795379537953795,
   "rho_within_perm_p": 0.8569143085691431,
   "n_prompts_rho": 1,
   "rho_within": {
    "p00": 0.01795379537953795
   },
   "rho_pooled": 0.01795379537953795,
   "top_bottom": {
    "n_top": 10,
    "n_bottom": 10,
    "mean_top": -0.4578376770019531,
    "mean_bottom": -0.4525994062423706,
    "diff": -0.005238270759582497,
    "mwu_p": 0.47267559351158717,
    "perm_p": 0.555044495550445,
    "prompt_sign": {
     "pos": 0,
     "neg": 1,
     "zero": 0
    }
   }
  }
 },
 "verdict": {
  "verdict": "판정 안 함",
  "reason": "online 은 code 확인용 (판정은 offline 본 실험)"
 },
 "inputs": {
  "ranks": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/vjs/first1/b20_ranks.csv",
  "videophy": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy/first1/videophy_per_video.csv",
  "videophy2": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/eval/physical_aware/videophy2/first1/videophy2_per_video.csv",
  "wmreward": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/record/videophy/first1/wmreward/scores.jsonl"
 }
}
- GPU-h: 0.50
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B21_fullcfg/eval/B21_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_fullcfg: WMReward 재현·VJS reward 교체 (본 config) (vjs_bon_matches_wmreward_bon_fullcfg) — 같은 후보 묶음의 Best-of-N: 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy SA·PC — 2026-11-24T08:27:51Z — 예
- 결론: 구축 완료 (판정은 offline 본 실험) | base: PC 0.125 SA 0.400 (PC−base 0.000, PC 승·무·패 [0, 40, 0]), surprise 0.482, VJS 510.163 | wmreward: PC 0.125 SA 0.475 (PC−base 0.000, PC 승·무·패 [1, 38, 1]), surprise 0.460, VJS 447.213 | vjs: PC 0.125 SA 0.450 (PC−base 0.000, PC 승·무·패 [0, 40, 0]), surprise 0.485, VJS 862.476
- 판정 기준: 구축 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 40,
   "n_scored": 40,
   "pc": 0.125,
   "sa": 0.4,
   "pc_raw_mean": 0.2313323974609375,
   "sa_raw_mean": 0.4143235802650452,
   "surprise": 0.48245964497327803,
   "vjs": 510.1627298355103,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    40,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    40,
    0
   ],
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    40,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    40,
    0
   ]
  },
  "wmreward": {
   "n_slots": 40,
   "n_scored": 40,
   "pc": 0.125,
   "sa": 0.475,
   "pc_raw_mean": 0.2483367919921875,
   "sa_raw_mean": 0.4129439353942871,
   "surprise": 0.4603463813662529,
   "vjs": 447.21298599243164,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.01700439453125,
   "pc_win_tie_loss_vs_base": [
    1,
    38,
    1
   ],
   "pc_raw_win_tie_loss_vs_base": [
    14,
    15,
    11
   ],
   "sa_minus_base": 0.075,
   "sa_raw_minus_base": -0.0013796448707580566,
   "sa_win_tie_loss_vs_base": [
    5,
    33,
    2
   ],
   "sa_raw_win_tie_loss_vs_base": [
    8,
    16,
    16
   ]
  },
  "vjs": {
   "n_slots": 40,
   "n_scored": 40,
   "pc": 0.125,
   "sa": 0.45,
   "pc_raw_mean": 0.2535430908203125,
   "sa_raw_mean": 0.4315980553627014,
   "surprise": 0.4849222421646118,
   "vjs": 862.4761425018311,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.022210693359375,
   "pc_win_tie_loss_vs_base": [
    0,
    40,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    12,
    21,
    7
   ],
   "sa_minus_base": 0.05,
   "sa_raw_minus_base": 0.01727447509765625,
   "sa_win_tie_loss_vs_base": [
    4,
    34,
    2
   ],
   "sa_raw_win_tie_loss_vs_base": [
    7,
    22,
    11
   ]
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first"
 }
}
- GPU-h: 18.79
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_fullcfg/eval/vjs_bon_matches_wmreward_bon_fullcfg.json`

## [online] _gen_rank_stage_fullcfg: 생성 영상 VJS 측정·상하위 선별 (본 config) (B20_fullcfg) — 같은 prompt × 여러 seed 생성 영상의 정확 VJS 순위와 상위·하위 목록 — 2026-11-24T11:56:53Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 예 = 모든 영상에 유한 정확 VJS, prompt 마다 상위·하위 k 개 목록 (구축 완료)
- 값: null
- GPU-h: 4.54
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20_fullcfg/eval/B20_fullcfg.json`

## [online] aprx_vjs_grad_matches_exact_grad: VJS gradient 근사 대 정확 (aprx_vjs_grad_matches_exact_grad) — full VJS 입력 gradient: 근사 방법의 방향 (cos) · VRAM · 시간 대 정확 gradient — 2026-11-24T12:48:08Z — 완료
- 결론: exact cos 1.000 peakVRAM×1.0(max) time×1.0; fwd_n1 cos 0.001 peakVRAM×(max) time×; fwd_n64 cos 0.006 peakVRAM×(max) time×; hcg_m1 cos 0.413 peakVRAM×0.31220518480560266(max) time×0.03445753953635117; hcg_m4 cos 0.013 peakVRAM×0.31220518480560266(max) time×0.1366061634008226; rsvd_k128 cos 0.894 peakVRAM×0.2748104642148554(max) time×0.209701568209539; rsvd_k32 cos 0.787 peakVRAM×0.22938231700106426(max) time×0.05480146557054332; rsvd_k8 cos 0.658 peakVRAM×0.21802462322782398(max) time×0.01630136580179343; 
- 판정 기준: 표로 판단: cos 평균 ≥ 0.9 이고 peak VRAM ≤ 0.5 × 정확
- 값: null
- GPU-h: 0.64
- 결과: `workdir/_analysis/physical_aware/aprx_vjs_grad_matches_exact_grad/eval/aprx_vjs_grad_matches_exact_grad.json`

## [online] aprx_vjs_grad_matches_exact_grad: VJS gradient 근사 대 정확 (aprx_vjs_grad_matches_exact_grad) — full VJS 입력 gradient: 근사 방법의 방향 (cos) · VRAM · 시간 대 정확 gradient — 2026-11-24T13:22:21Z — 완료
- 결론: exact cos 1.000 peakVRAM×1.0(max) time×1.0; fwd_n1 cos 0.001 peakVRAM×(max) time×; fwd_n64 cos 0.006 peakVRAM×(max) time×; hcg_m1 cos 0.413 peakVRAM×0.31220518480560266(max) time×0.03445753953635117; hcg_m4 cos 0.013 peakVRAM×0.31220518480560266(max) time×0.1366061634008226; rsvd_k128 cos 0.894 peakVRAM×0.2748104642148554(max) time×0.209701568209539; rsvd_k256 cos 0.942 peakVRAM×0.33517168931783864(max) time×0.41528614472437936; rsvd_k32 cos 0.787 peakVRAM×0.22938231700106426(max) time×0.05480146557054332; rsvd_k512 cos 0.965 peakVRAM×0.4565283088283601(max) time×0.8303472600790534; rsvd_k8 cos 0.658 peakVRAM×0.21802462322782398(max) time×0.01630136580179343; 
- 판정 기준: 표로 판단: cos 평균 ≥ 0.9 이고 peak VRAM ≤ 0.5 × 정확
- 값: null
- GPU-h: 0.55
- 결과: `workdir/_analysis/physical_aware/aprx_vjs_grad_matches_exact_grad/eval/aprx_vjs_grad_matches_exact_grad.json`

## [online] aprx_vjs_grad_matches_exact_grad: VJS gradient 근사 대 정확 (aprx_vjs_grad_matches_exact_grad) — full VJS 입력 gradient: 근사 방법의 방향 (cos) · VRAM · 시간 대 정확 gradient — 2026-11-24T17:31:43Z — 완료
- 결론: exact cos 1.000 peakVRAM×1.0(max) time×1.0; eig_n256 cos 0.849 peakVRAM×0.21306306898046581(max) time×0.40096341373074074; eig_n64 cos 0.659 peakVRAM×0.2130446776926816(max) time×0.24790051949398315; fwd_n64 cos 0.006 peakVRAM×(max) time×; mfree cos 1.000 peakVRAM×0.21314188878525545(max) time×1.015884297665934; rsvd_k128 cos 0.852 peakVRAM×0.27412214442415567(max) time×0.22203365585252063; rsvd_k256 cos 0.928 peakVRAM×0.33468202777084455(max) time×0.4425314573126707; rsvd_k32 cos 0.710 peakVRAM×0.2287035455775521(max) time×0.05928897841834881; rsvd_k512 cos 0.976 peakVRAM×0.45580179446422237(max) time×0.8883827627109419; rsvd_k8 cos 0.575 peakVRAM×0.21734823903419467(max) time×0.0172692300560101; 
- 판정 기준: 표로 판단: cos 평균 ≥ 0.9 이고 peak VRAM ≤ 0.5 × 정확
- 값: null
- GPU-h: 1.90
- 결과: `workdir/_analysis/physical_aware/aprx_vjs_grad_matches_exact_grad/eval/aprx_vjs_grad_matches_exact_grad.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-24T22:49:20Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 2.46
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_triplet_dpo_improves_phys: VJS triplet Flow-DPO 대 base·무작위 짝 (vjs_triplet_dpo_improves_phys) — base (학습 없음, vjs/baselines/base.sh) · dpo_vjs · dpo_random 을 같은 VideoPhy 344 seed 42 로 생성·평가해 arm × SA·PC·VP2·u_mag 표 — 2026-11-24T22:57:14Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 표만 (미리 정한 비교: dpo_vjs − base 와 dpo_random − base 의 VideoPhy PC 원점수 짝 차이·95% CI·부호 p, SA·VP2·u_mag 같이; 판정 문구 없음)
- 값: null
- GPU-h: 0.40
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_dpo_improves_phys/eval/vjs_triplet_dpo_improves_phys.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-25T08:22:05Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 세 arm 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 9.54
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_triplet_real_db_agrees_pc: 실영상 VJS triplet DB (SSv2) (vjs_triplet_real_db_agrees_pc) — SSv2 물리 행동 caption 마다 실영상 K 개의 정확 VJS 최대·최소 짝 + VideoPhy PC 일치율 — 2026-11-25T08:22:16Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 완료 = triplets.jsonl·db_summary.json; PC 일치율·이항 p·순열 p 는 결과 (판정 아님)
- 값: null
- GPU-h: 7.84
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_db_agrees_pc/ssv2100x4_jT16fps4/eval/vjs_triplet_real_db_agrees_pc.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-26T11:16:41Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs·aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 2.16
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-26T14:16:53Z — 예
- 결론: 구축 완료 (판정은 offline 본 실험) | base: PC 0.300 SA 0.700 (PC−base 0.000, PC 승·무·패 [0, 10, 0]), surprise 0.481, VJS 793.445 | wmreward: PC 0.200 SA 0.400 (PC−base -0.100, PC 승·무·패 [1, 7, 2]), surprise 0.455, VJS 339.094 | vjs: PC 0.300 SA 0.700 (PC−base 0.000, PC 승·무·패 [0, 10, 0]), surprise 0.478, VJS 861.888 | aprx_top1: PC 0.200 SA 0.700 (PC−base -0.100, PC 승·무·패 [1, 7, 2]), surprise 0.479, VJS 608.047
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs·aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 10,
   "n_scored": 10,
   "pc": 0.3,
   "sa": 0.7,
   "pc_raw_mean": 0.37418212890625,
   "sa_raw_mean": 0.5814186096191406,
   "surprise": 0.4808811068534851,
   "vjs": 793.4445449829102,
   "vp2_n_scored": 10,
   "vp2_sa_mean": 4.2,
   "vp2_pc_mean": 4.4,
   "vp2_sa_ge4": 0.7,
   "vp2_pc_ge4": 0.9,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "pc_minus_wmreward": 0.1,
   "pc_raw_minus_wmreward": 0.02041015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "sa_minus_wmreward": 0.3,
   "sa_raw_minus_wmreward": 0.16156845092773436
  },
  "wmreward": {
   "n_slots": 10,
   "n_scored": 10,
   "pc": 0.2,
   "sa": 0.4,
   "pc_raw_mean": 0.35377197265625,
   "sa_raw_mean": 0.41985015869140624,
   "surprise": 0.4545796990394592,
   "vjs": 339.09351959228513,
   "vp2_n_scored": 10,
   "vp2_sa_mean": 4.3,
   "vp2_pc_mean": 4.1,
   "vp2_sa_ge4": 0.7,
   "vp2_pc_ge4": 0.8,
   "pc_minus_base": -0.1,
   "pc_raw_minus_base": -0.02041015625,
   "pc_win_tie_loss_vs_base": [
    1,
    7,
    2
   ],
   "pc_raw_win_tie_loss_vs_base": [
    3,
    3,
    4
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.3,
   "sa_raw_minus_base": -0.16156845092773436,
   "sa_win_tie_loss_vs_base": [
    0,
    7,
    3
   ],
   "sa_raw_win_tie_loss_vs_base": [
    4,
    2,
    4
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 10,
   "n_scored": 10,
   "pc": 0.3,
   "sa": 0.7,
   "pc_raw_mean": 0.33948974609375,
   "sa_raw_mean": 0.6036506652832031,
   "surprise": 0.478406822681427,
   "vjs": 861.888070678711,
   "vp2_n_scored": 10,
   "vp2_sa_mean": 4.3,
   "vp2_pc_mean": 4.3,
   "vp2_sa_ge4": 0.8,
   "vp2_pc_ge4": 0.9,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": -0.0346923828125,
   "pc_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    8,
    2
   ],
   "pc_minus_wmreward": 0.1,
   "pc_raw_minus_wmreward": -0.0142822265625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0222320556640625,
   "sa_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    1,
    8,
    1
   ],
   "sa_minus_wmreward": 0.3,
   "sa_raw_minus_wmreward": 0.18380050659179686
  },
  "aprx_top1": {
   "n_slots": 10,
   "n_scored": 10,
   "pc": 0.2,
   "sa": 0.7,
   "pc_raw_mean": 0.31907958984375,
   "sa_raw_mean": 0.5874885559082031,
   "surprise": 0.47903352975845337,
   "vjs": 608.0465187072754,
   "vp2_n_scored": 10,
   "vp2_sa_mean": 4.4,
   "vp2_pc_mean": 4.1,
   "vp2_sa_ge4": 0.8,
   "vp2_pc_ge4": 0.8,
   "pc_minus_base": -0.1,
   "pc_raw_minus_base": -0.0551025390625,
   "pc_win_tie_loss_vs_base": [
    1,
    7,
    2
   ],
   "pc_raw_win_tie_loss_vs_base": [
    3,
    2,
    5
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": -0.0346923828125,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0060699462890625,
   "sa_win_tie_loss_vs_base": [
    0,
    10,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    4,
    3,
    3
   ],
   "sa_minus_wmreward": 0.3,
   "sa_raw_minus_wmreward": 0.16763839721679688
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "aprx_top1": "argmax(sign·S_1), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first"
 }
}
- GPU-h: 1.63
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_triplet_real_db_agrees_pc: 실영상 VJS triplet DB (SSv2) (vjs_triplet_real_db_agrees_pc) — SSv2 물리 행동 caption 마다 실영상 K 개의 정확 VJS 최대·최소 짝 + VideoPhy PC 일치율 — 2026-11-26T14:17:32Z — 완료
- 결론: 실영상 DB 짝 10 (small 2): VJS pos 의 PC 가 더 높음 3/10 (동점 2) = 0.3, 순열 p 0.7981009495252374
- 판정 기준: 구축 완료 = triplets.jsonl·db_summary.json; PC 일치율·이항 p·순열 p 는 결과 (판정 아님)
- 값: {
 "source": "Something-Something v2",
 "n_videos": 40,
 "n_captions": 10,
 "n_pairs": 10,
 "vjs_sign": 1,
 "d_vjs_median": 1406.7768325805664,
 "small_frac": 0.5,
 "n_small_margin": 2,
 "pc_agree_all": {
  "agree": 3,
  "disagree": 5,
  "tie": 2,
  "n": 10,
  "rate_all": 0.3,
  "rate": 0.375,
  "binom_p": 0.7265625
 },
 "pc_agree_not_small": {
  "agree": 2,
  "disagree": 5,
  "tie": 1,
  "n": 8,
  "rate_all": 0.25,
  "rate": 0.2857142857142857,
  "binom_p": 0.453125
 },
 "sa_agree_all": {
  "agree": 4,
  "disagree": 6,
  "tie": 0,
  "n": 10,
  "rate_all": 0.4,
  "rate": 0.4,
  "binom_p": 0.75390625
 },
 "pc_perm_p": 0.7981009495252374,
 "n_perm": 2000,
 "n_umag_missing": 0,
 "abs_d_umag_mean": 1.0240478277206422,
 "vjs_dir": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/vjs_triplets/ssv210x4_jT16fps4/record/vjs",
 "metrics": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/vjs_triplets/ssv210x4_jT16fps4/eval/umag/metrics.jsonl",
 "videophy": "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/vjs_triplets/ssv210x4_jT16fps4/eval/videophy/videophy_per_video.csv"
}
- GPU-h: 3.00
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_db_agrees_pc/ssv210x4_jT16fps4/eval/vjs_triplet_real_db_agrees_pc.json`

## [online] vjs_triplet_real_dpo_improves_phys: 실영상 VJS triplet Flow-DPO 대 base·무작위 짝 (vjs_triplet_real_dpo_improves_phys) — base (학습 없음, vjs/baselines/base.sh) · dpo_vjs · dpo_random 을 같은 VideoPhy 앞 100 (TP_EVAL_SET) seed 42 로 생성·평가해 arm × SA·PC·VP2·u_mag 표 — 2026-11-26T15:40:33Z — 실패
- 결론: 표에는 base arm 이 있어야 함 (TP_ARMS 에 base)
- 판정 기준: 표만 (미리 정한 비교: dpo_vjs − base 와 dpo_random − base 의 VideoPhy PC 원점수 짝 차이·95% CI·부호 p, SA·VP2·u_mag 같이; 판정 문구 없음)
- 값: null
- GPU-h: 1.36
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_dpo_improves_phys/ssv210x4_jT16fps4/eval/vjs_triplet_real_dpo_improves_phys.json`

## [online] vjs_triplet_real_dpo_improves_phys: 실영상 VJS triplet Flow-DPO 대 base·무작위 짝 (vjs_triplet_real_dpo_improves_phys) — base (학습 없음, vjs/baselines/base.sh) · dpo_vjs · dpo_random 을 같은 VideoPhy 앞 100 (TP_EVAL_SET) seed 42 로 생성·평가해 arm × SA·PC·VP2·u_mag 표 — 2026-11-27T03:03:55Z — 실패
- 결론: 표에는 base arm 이 있어야 함 (TP_ARMS 에 base)
- 판정 기준: 표만 (미리 정한 비교: dpo_vjs − base 와 dpo_random − base 의 VideoPhy PC 원점수 짝 차이·95% CI·부호 p, SA·VP2·u_mag 같이; 판정 문구 없음)
- 값: null
- GPU-h: 1.77
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_dpo_improves_phys/ssv210x4_jT16fps4/eval/vjs_triplet_real_dpo_improves_phys.json`

## [online] vjs_triplet_real_dpo_improves_phys: 실영상 VJS triplet Flow-DPO 대 base·무작위 짝 (vjs_triplet_real_dpo_improves_phys) — base (학습 없음, vjs/baselines/base.sh) · dpo_vjs · dpo_random 을 같은 VideoPhy 앞 100 (TP_EVAL_SET) seed 42 로 생성·평가해 arm × SA·PC·VP2·u_mag 표 — 2026-11-27T04:27:10Z — 실패
- 결론: 표에는 base arm 이 있어야 함 (TP_ARMS 에 base)
- 판정 기준: 표만 (미리 정한 비교: dpo_vjs − base 와 dpo_random − base 의 VideoPhy PC 원점수 짝 차이·95% CI·부호 p, SA·VP2·u_mag 같이; 판정 문구 없음)
- 값: null
- GPU-h: 3.16
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_dpo_improves_phys/ssv210x4_jT16fps4/eval/vjs_triplet_real_dpo_improves_phys.json`

## [online] B9: baseline (Wan, online) (B9) — baseline 한 arm: 학습 → 생성 → VideoPhy·VideoPhy-2·정확 VJS·지표 — 2026-11-27T05:54:31Z — 완료
- 결론: arm baseline 학습·생성·VideoPhy·VJS·지표 끝 (B9_SKIP_TABLE=1: 표는 make_table_<model>.sh) | workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/baseline 
- 판정 기준: 표 없음 (arm 하나; 비교는 make_full_table_wan22.sh)
- 값: null
- GPU-h: 0.43
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/baseline/eval/B9.json`

## [online] vjs_triplet_real_dpo_improves_phys: 실영상 VJS triplet Flow-DPO 대 base·무작위 짝 (vjs_triplet_real_dpo_improves_phys) — base (학습 없음, vjs/baselines/base.sh) · dpo_vjs · dpo_random 을 같은 VideoPhy 앞 100 (TP_EVAL_SET) seed 42 로 생성·평가해 arm × SA·PC·VP2·u_mag 표 — 2026-11-27T05:57:15Z — 완료
- 결론: base: SA 0.5 PC 0.3 (raw 0.531/0.366) VP2 SA 4.3 PC 4.4 u_mag 2.88; dpo_vjs: SA 0.4 PC 0.4 (raw 0.428/0.385) VP2 SA 4.1 PC 4.4 u_mag 2.71; dpo_random: SA 0.5 PC 0.3 (raw 0.481/0.372) VP2 SA 4.1 PC 4.4 u_mag 2.99; grpo_vjs: SA 0.4 PC 0.1 (raw 0.369/0.223) VP2 SA 3.7 PC 4.3 u_mag 2.94; grpo_random: SA 0.5 PC 0.3 (raw 0.454/0.354) VP2 SA 4.1 PC 4.4 u_mag 2.63 | dpo_vjs−base ΔPC raw 0.0195 CI ['-0.0838', '0.134'] p 1; dpo_random−base ΔPC raw 0.00588 CI ['-0.0384', '0.043'] p 0.727; grpo_vjs−base ΔPC raw -0.143 CI ['-0.223', '-0.074'] p 0.0215; grpo_random−base ΔPC raw -0.0124 CI ['-0.0661', '0.0423'] p 0.754 | DB: VJS chosen PC 높음 3/10
- 판정 기준: 표만 (미리 정한 비교: dpo_vjs − base 와 dpo_random − base 의 VideoPhy PC 원점수 짝 차이·95% CI·부호 p, SA·VP2·u_mag 같이; 판정 문구 없음)
- 값: {
 "ref": "base",
 "arms": {
  "base": {
   "n_videophy": 10,
   "SA_raw": 0.5308822631835938,
   "PC_raw": 0.3659912109375,
   "SA": 0.5,
   "PC": 0.3,
   "n_videophy2": 10,
   "VP2_SA": 4.3,
   "VP2_PC": 4.4,
   "VP2_SA_ge4": 0.7,
   "VP2_PC_ge4": 0.8,
   "n_umag": 10,
   "u_mag": 2.881680488586426,
   "files": [
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/baseline/eval/physical_aware/videophy/first10/videophy_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/baseline/eval/physical_aware/videophy2/first10/videophy2_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/baseline/eval/physical_aware/pgml_metrics/first10/pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl"
   ]
  },
  "dpo_vjs": {
   "n_videophy": 10,
   "SA_raw": 0.4283638000488281,
   "PC_raw": 0.3854736328125,
   "SA": 0.4,
   "PC": 0.4,
   "n_videophy2": 10,
   "VP2_SA": 4.1,
   "VP2_PC": 4.4,
   "VP2_SA_ge4": 0.7,
   "VP2_PC_ge4": 0.9,
   "n_umag": 10,
   "u_mag": 2.7063625335693358,
   "files": [
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy/first10/videophy_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy2/first10/videophy2_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/pgml_metrics/first10/pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl"
   ]
  },
  "dpo_random": {
   "n_videophy": 10,
   "SA_raw": 0.48080644607543943,
   "PC_raw": 0.371875,
   "SA": 0.5,
   "PC": 0.3,
   "n_videophy2": 10,
   "VP2_SA": 4.1,
   "VP2_PC": 4.4,
   "VP2_SA_ge4": 0.7,
   "VP2_PC_ge4": 0.9,
   "n_umag": 10,
   "u_mag": 2.9876132249832152,
   "files": [
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy/first10/videophy_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy2/first10/videophy2_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_dpo_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=2/beta=5000/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/pgml_metrics/first10/pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl"
   ]
  },
  "grpo_vjs": {
   "n_videophy": 10,
   "SA_raw": 0.3685960292816162,
   "PC_raw": 0.22333221435546874,
   "SA": 0.4,
   "PC": 0.1,
   "n_videophy2": 10,
   "VP2_SA": 3.7,
   "VP2_PC": 4.3,
   "VP2_SA_ge4": 0.6,
   "VP2_PC_ge4": 0.8,
   "n_umag": 10,
   "u_mag": 2.9428478240966798,
   "files": [
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy/first10/videophy_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy2/first10/videophy2_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/pgml_metrics/first10/pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl"
   ]
  },
  "grpo_random": {
   "n_videophy": 10,
   "SA_raw": 0.45412683486938477,
   "PC_raw": 0.35361328125,
   "SA": 0.5,
   "PC": 0.3,
   "n_videophy2": 10,
   "VP2_SA": 4.1,
   "VP2_PC": 4.4,
   "VP2_SA_ge4": 0.7,
   "VP2_PC_ge4": 0.9,
   "n_umag": 10,
   "u_mag": 2.634136128425598,
   "files": [
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy/first10/videophy_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/videophy2/first10/videophy2_per_video.csv",
    "/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_triplet_grpo_offline_random/res=480x832x49/steps=200/lr=5e-5/rank=16/batch=1/beta=5000/group=adv/db=ssv210x4_jT16fps4/seed=0/eval/physical_aware/pgml_metrics/first10/pgml_clip-vit-base-patch32_hed3b67cc/metrics.jsonl"
   ]
  }
 },
 "vs_ref": {
  "dpo_vjs": {
   "videophy_SA_raw": {
    "n": 10,
    "mean_diff": -0.10251846313476562,
    "ci95": [
     -0.20255109786987305,
     -0.016915168762207042
    ],
    "sign_p": 0.109375,
    "up": 2,
    "down": 8
   },
   "videophy_PC_raw": {
    "n": 10,
    "mean_diff": 0.019482421875,
    "ci95": [
     -0.08384521484374999,
     0.13419433593749994
    ],
    "sign_p": 1.0,
    "up": 5,
    "down": 5
   },
   "videophy2_SA": {
    "n": 10,
    "mean_diff": -0.2,
    "ci95": [
     -0.5,
     0.0
    ],
    "sign_p": 0.5,
    "up": 0,
    "down": 2
   },
   "videophy2_PC": {
    "n": 10,
    "mean_diff": 0.0,
    "ci95": [
     -0.4,
     0.4
    ],
    "sign_p": 1.0,
    "up": 2,
    "down": 2
   },
   "u_mag": {
    "n": 10,
    "mean_diff": -0.17531795501708985,
    "ci95": [
     -0.31769931912422184,
     -0.051598922610282955
    ],
    "sign_p": 0.021484375,
    "up": 1,
    "down": 9
   }
  },
  "dpo_random": {
   "videophy_SA_raw": {
    "n": 10,
    "mean_diff": -0.0500758171081543,
    "ci95": [
     -0.12261487960815429,
     0.02422350406646726
    ],
    "sign_p": 0.2890625,
    "up": 2,
    "down": 6
   },
   "videophy_PC_raw": {
    "n": 10,
    "mean_diff": 0.0058837890625,
    "ci95": [
     -0.03837890625,
     0.043043212890624995
    ],
    "sign_p": 0.7265625,
    "up": 5,
    "down": 3
   },
   "videophy2_SA": {
    "n": 10,
    "mean_diff": -0.2,
    "ci95": [
     -0.5,
     0.0
    ],
    "sign_p": 0.5,
    "up": 0,
    "down": 2
   },
   "videophy2_PC": {
    "n": 10,
    "mean_diff": 0.0,
    "ci95": [
     -0.3,
     0.3
    ],
    "sign_p": 1.0,
    "up": 1,
    "down": 1
   },
   "u_mag": {
    "n": 10,
    "mean_diff": 0.10593273639678955,
    "ci95": [
     -0.10746271550655365,
     0.35747517049312577
    ],
    "sign_p": 0.75390625,
    "up": 6,
    "down": 4
   }
  },
  "grpo_vjs": {
   "videophy_SA_raw": {
    "n": 10,
    "mean_diff": -0.16228623390197755,
    "ci95": [
     -0.28567668318748474,
     -0.055306669473648186
    ],
    "sign_p": 0.109375,
    "up": 2,
    "down": 8
   },
   "videophy_PC_raw": {
    "n": 10,
    "mean_diff": -0.14265899658203124,
    "ci95": [
     -0.22304889678955078,
     -0.07403907775878911
    ],
    "sign_p": 0.021484375,
    "up": 1,
    "down": 9
   },
   "videophy2_SA": {
    "n": 10,
    "mean_diff": -0.6,
    "ci95": [
     -1.0,
     -0.2
    ],
    "sign_p": 0.0625,
    "up": 0,
    "down": 5
   },
   "videophy2_PC": {
    "n": 10,
    "mean_diff": -0.1,
    "ci95": [
     -0.6,
     0.5
    ],
    "sign_p": 0.6875,
    "up": 2,
    "down": 4
   },
   "u_mag": {
    "n": 10,
    "mean_diff": 0.061167335510253905,
    "ci95": [
     -0.41727263271808623,
     0.4163210773468017
    ],
    "sign_p": 0.34375,
    "up": 7,
    "down": 3
   }
  },
  "grpo_random": {
   "videophy_SA_raw": {
    "n": 10,
    "mean_diff": -0.07675542831420898,
    "ci95": [
     -0.17588939666748046,
     -0.0007852363586426048
    ],
    "sign_p": 0.1796875,
    "up": 2,
    "down": 7
   },
   "videophy_PC_raw": {
    "n": 10,
    "mean_diff": -0.0123779296875,
    "ci95": [
     -0.0661279296875,
     0.042311401367187494
    ],
    "sign_p": 0.75390625,
    "up": 4,
    "down": 6
   },
   "videophy2_SA": {
    "n": 10,
    "mean_diff": -0.2,
    "ci95": [
     -0.5,
     0.0
    ],
    "sign_p": 0.5,
    "up": 0,
    "down": 2
   },
   "videophy2_PC": {
    "n": 10,
    "mean_diff": 0.0,
    "ci95": [
     -0.5,
     0.5
    ],
    "sign_p": 1.0,
    "up": 3,
    "down": 3
   },
   "u_mag": {
    "n": 10,
    "mean_diff": -0.24754436016082765,
    "ci95": [
     -0.478416581749916,
     -0.03990249365568186
    ],
    "sign_p": 0.109375,
    "up": 2,
    "down": 8
   }
  }
 }
}
- GPU-h: 0.48
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_triplet_real_dpo_improves_phys/ssv210x4_jT16fps4/eval/vjs_triplet_real_dpo_improves_phys.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-27T08:12:46Z — 예
- 결론: 구축 완료 (판정은 offline 본 실험) | base: PC 0.000 SA 0.000 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.473, VJS 698.000 | wmreward: PC 0.250 SA 0.000 (PC−base 0.250, PC 승·무·패 [1, 3, 0]), surprise 0.429, VJS 1043.873 | vjs: PC 0.000 SA 0.000 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.434, VJS 1049.096 | aprx_top1: PC 0.000 SA 0.000 (PC−base 0.000, PC 승·무·패 [0, 4, 0]), surprise 0.453, VJS 797.121
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.0,
   "pc_raw_mean": 0.2255859375,
   "sa_raw_mean": 0.00029653310775756836,
   "surprise": 0.47295109927654266,
   "vjs": 698.0002822875977,
   "vp2_n_scored": 4,
   "vp2_sa_mean": 2.25,
   "vp2_pc_mean": 5.0,
   "vp2_sa_ge4": 0.0,
   "vp2_pc_ge4": 1.0,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_minus_wmreward": -0.25,
   "pc_raw_minus_wmreward": -0.163818359375,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": -5.036592483520508e-05
  },
  "wmreward": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.25,
   "sa": 0.0,
   "pc_raw_mean": 0.389404296875,
   "sa_raw_mean": 0.00034689903259277344,
   "surprise": 0.4289111942052841,
   "vjs": 1043.8733673095703,
   "vp2_n_scored": 4,
   "vp2_sa_mean": 2.25,
   "vp2_pc_mean": 4.75,
   "vp2_sa_ge4": 0.0,
   "vp2_pc_ge4": 1.0,
   "pc_minus_base": 0.25,
   "pc_raw_minus_base": 0.163818359375,
   "pc_win_tie_loss_vs_base": [
    1,
    3,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    3,
    0,
    1
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 5.036592483520508e-05,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    2,
    0,
    2
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.0,
   "pc_raw_mean": 0.239501953125,
   "sa_raw_mean": 0.00028079748153686523,
   "surprise": 0.4342101961374283,
   "vjs": 1049.096206665039,
   "vp2_n_scored": 4,
   "vp2_sa_mean": 2.25,
   "vp2_pc_mean": 4.75,
   "vp2_sa_ge4": 0.0,
   "vp2_pc_ge4": 1.0,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.013916015625,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    2,
    1,
    1
   ],
   "pc_minus_wmreward": -0.25,
   "pc_raw_minus_wmreward": -0.14990234375,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": -1.5735626220703125e-05,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    1,
    1,
    2
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": -6.61015510559082e-05
  },
  "aprx_top1": {
   "n_slots": 4,
   "n_scored": 4,
   "pc": 0.0,
   "sa": 0.0,
   "pc_raw_mean": 0.21826171875,
   "sa_raw_mean": 0.00017637014389038086,
   "surprise": 0.45296840369701385,
   "vjs": 797.1205368041992,
   "vp2_n_scored": 4,
   "vp2_sa_mean": 2.25,
   "vp2_pc_mean": 5.0,
   "vp2_sa_ge4": 0.0,
   "vp2_pc_ge4": 1.0,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": -0.00732421875,
   "pc_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    3,
    1
   ],
   "pc_minus_wmreward": -0.25,
   "pc_raw_minus_wmreward": -0.171142578125,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": -0.0001201629638671875,
   "sa_win_tie_loss_vs_base": [
    0,
    4,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    3,
    1
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": -0.00017052888870239258
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "aprx_top1": "argmax(sign·S_1), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first"
 }
}
- GPU-h: 1.12
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T08:15:10Z — 부분
- 결론: proxy 대 PC Spearman 표: 표가 있는 DB gen (이번 실행 gen) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 1.16
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T08:15:48Z — 부분
- 결론: proxy 대 PC Spearman 표: 표가 있는 DB gen (이번 실행 gen) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 0.01
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T08:44:14Z — 부분
- 결론: proxy 대 PC Spearman 표: 표가 있는 DB gen (이번 실행 gen) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 0.47
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] leading_sgv_orders_like_pc_a6000_n100: VJS leading singular value 분석 (A6000, 100 개) (leading_sgv_orders_like_pc_a6000_n100) — PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2) — 2026-11-27T13:47:46Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 2.64
- 결과: `workdir/_analysis/physical_aware/leading_sgv_orders_like_pc_a6000_n100/eval/leading_sgv_orders_like_pc_a6000_n100.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T13:47:47Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 2.64
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T13:55:59Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 0.01
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-27T23:38:54Z — 부분
- 결론: proxy 대 PC Spearman 표: 표가 있는 DB gen openvid (이번 실행 openvid gen) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 9.63
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] leading_sgv_intphys2_pairs: VJS leading sgv IntPhys 2 짝 측정 (leading_sgv_intphys2_pairs) — PC 로 줄 세운 순서 대 full VJS · 근사 top-k VJS 로 줄 세운 순서 (OpenVid · IntPhys 2) — 2026-11-28T02:26:06Z — 완료
- 결론: intphys2 full_vjs τ_b -0.334; intphys2 approx_top1 τ_b -0.189; intphys2 approx_top2 τ_b -0.221; intphys2 approx_top4 τ_b -0.257; intphys2 approx_top8 τ_b -0.279; intphys2 approx_top16 τ_b -0.302; intphys2 approx_top32 τ_b -0.315; intphys2 approx_top64 τ_b -0.32; intphys2 approx_top128 τ_b -0.324; intphys2 approx_top256 τ_b -0.329; intphys2 approx_top512 τ_b -0.333; 
- 판정 기준: 구축: dataset 마다 영상 전부에 full VJS · singular value · PC 가 있고 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 13.47
- 결과: `workdir/_analysis/physical_aware/leading_sgv_intphys2_pairs/eval/leading_sgv_intphys2_pairs.json`

## [online] truncated_vjs_beats_full_vjs: truncated VJS 대 full VJS (truncated_vjs_beats_full_vjs) — leading sgv 로 자른 truncated VJS 가 full VJS 보다 물리 타당성 (PC · IntPhys 2 label) 과 더 맞는가 — 2026-11-28T02:47:10Z — 완료
- 결론: openvid Full ρ 0.259 Δρ - p_boot0 - 짝 p -; openvid Top-16 ρ 0.144 Δρ -0.115 p_boot0 0.985 짝 p -; intphys2_pairs Full ρ -0.497 Δρ - p_boot0 - 짝 p -; intphys2_pairs Top-16 ρ -0.452 Δρ 0.046 p_boot0 0.119 짝 p 0.987; 
- 판정 기준: 표로 판단: 고르는 데 안 쓴 DB 에서 Δρ_k > 0 Holm p < 0.05 (또는 고른 k 의 p_boot0 < 0.05), IntPhys 2 짝 순열 Holm p < 0.05 (sig_holm_pair)
- 값: null
- GPU-h: 0.00
- 결과: `workdir/_analysis/physical_aware/truncated_vjs_beats_full_vjs/eval/truncated_vjs_beats_full_vjs.json`

## [online] topk_vjs_and_wmreward_track_pc_db100: Full VJS·Top-k·WMReward 대 PC Spearman (DB 3 × 100) (topk_vjs_and_wmreward_track_pc_db100) — 생성형 (prompt 100 × seed 1)·OpenVid·IntPhys 2 각 100 영상에서 proxy 대 VideoPhy PC Spearman ρ (p < 0.05 표시) — 2026-11-29T04:00:21Z — 완료
- 결론: proxy 대 PC Spearman 표: 표가 있는 DB gen openvid intphys2 (이번 실행 intphys2) → results/proxy_pc_spearman_table.md (판정은 표를 보고 사용자가)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 합친 표가 만들어짐 (판정은 표를 보고 사용자가)
- 값: null
- GPU-h: 0.90
- 결과: `workdir/_analysis/physical_aware/topk_vjs_and_wmreward_track_pc_db100/eval/topk_vjs_and_wmreward_track_pc_db100.json`

## [online] vjepa_proxy_holdout_db100: V-JEPA proxy 보류 영상 DB (생성형 seed 1000 · OpenVid seed 1) (vjepa_proxy_holdout_db100) — dev 와 겹치지 않는 영상 200 개의 PC·Full VJS·WMReward (proxy 확정용) — 2026-11-29T08:00:11Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 표가 만들어짐
- 값: null
- GPU-h: 3.08
- 결과: `workdir/_analysis/physical_aware/vjepa_proxy_holdout_db100/eval/vjepa_proxy_holdout_db100.json`

## [online] vjepa_proxy_holdout_db100: V-JEPA proxy 보류 영상 DB (생성형 seed 1000 · OpenVid seed 1) (vjepa_proxy_holdout_db100) — dev 와 겹치지 않는 영상 200 개의 PC·Full VJS·WMReward (proxy 확정용) — 2026-11-29T10:26:22Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축: DB 마다 영상 전부에 full VJS · sv · PC · WMReward 가 있고 표가 만들어짐
- 값: null
- GPU-h: 2.18
- 결과: `workdir/_analysis/physical_aware/vjepa_proxy_holdout_db100/eval/vjepa_proxy_holdout_db100.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-29T11:00:14Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 0.04
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-29T11:09:28Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 0.15
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-29T15:21:47Z — 부분
- 결론: 구축 부분 (arm base wmreward voe; 판정은 offline 본 실험) | base: PC 0.190 SA 0.430 (PC−base 0.000, PC 승·무·패 [0, 100, 0]), surprise 0.473, VJS 1064.220 | wmreward: PC 0.170 SA 0.390 (PC−base -0.020, PC 승·무·패 [8, 82, 10]), surprise 0.450, VJS 1064.220 | voe: PC 0.150 SA 0.350 (PC−base -0.040, PC 승·무·패 [6, 84, 10]), surprise 0.458, VJS n/a
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.19,
   "sa": 0.43,
   "pc_raw_mean": 0.281749267578125,
   "sa_raw_mean": 0.40239309787750244,
   "surprise": 0.4728016257286072,
   "vjs": 1064.2197265625,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.0,
   "vp2_sa_ge4": 0.64,
   "vp2_pc_ge4": 0.73,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_minus_wmreward": 0.02,
   "pc_raw_minus_wmreward": 0.00259185791015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.029218978881835937
  },
  "wmreward": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.17,
   "sa": 0.39,
   "pc_raw_mean": 0.27915740966796876,
   "sa_raw_mean": 0.3731741189956665,
   "surprise": 0.449885750412941,
   "vjs": 1064.2197265625,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.83,
   "vp2_pc_mean": 3.96,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.74,
   "pc_minus_base": -0.02,
   "pc_raw_minus_base": -0.00259185791015625,
   "pc_win_tie_loss_vs_base": [
    8,
    82,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    39,
    33,
    28
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.029218978881835937,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    36,
    31,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "voe": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.15,
   "sa": 0.35,
   "pc_raw_mean": 0.25306121826171873,
   "sa_raw_mean": 0.35760711669921874,
   "surprise": 0.4579584687948227,
   "vjs": null,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 3.89,
   "vp2_sa_ge4": 0.67,
   "vp2_pc_ge4": 0.68,
   "pc_minus_base": -0.04,
   "pc_raw_minus_base": -0.02868804931640625,
   "pc_win_tie_loss_vs_base": [
    6,
    84,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    31,
    42
   ],
   "pc_minus_wmreward": -0.02,
   "pc_raw_minus_wmreward": -0.02609619140625,
   "sa_minus_base": -0.08,
   "sa_raw_minus_base": -0.04478598117828369,
   "sa_win_tie_loss_vs_base": [
    5,
    82,
    13
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    30,
    36
   ],
   "sa_minus_wmreward": -0.04,
   "sa_raw_minus_wmreward": -0.015567002296447753
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first"
 }
}
- GPU-h: 4.20
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-29T23:43:45Z — 중단
- 결론: 신호 TERM 를 받아 멈춤 (같은 명령으로 이어서)
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: null
- GPU-h: 8.22
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-11-30T18:10:57Z — 예
- 결론: 구축 예 (arm base wmreward vjs voe; 판정은 offline 본 실험) | base: PC 0.190 SA 0.430 (PC−base 0.000, PC 승·무·패 [0, 100, 0]), surprise 0.473, VJS 652.651 | wmreward: PC 0.170 SA 0.390 (PC−base -0.020, PC 승·무·패 [8, 82, 10]), surprise 0.450, VJS 242.036 | vjs: PC 0.180 SA 0.460 (PC−base -0.010, PC 승·무·패 [2, 95, 3]), surprise 0.473, VJS 700.267 | voe: PC 0.150 SA 0.350 (PC−base -0.040, PC 승·무·패 [6, 84, 10]), surprise 0.458, VJS 264.683
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.19,
   "sa": 0.43,
   "pc_raw_mean": 0.281749267578125,
   "sa_raw_mean": 0.40239309787750244,
   "surprise": 0.4728016257286072,
   "vjs": 652.6512917327881,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.0,
   "vp2_sa_ge4": 0.64,
   "vp2_pc_ge4": 0.73,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_minus_wmreward": 0.02,
   "pc_raw_minus_wmreward": 0.00259185791015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.029218978881835937
  },
  "wmreward": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.17,
   "sa": 0.39,
   "pc_raw_mean": 0.27915740966796876,
   "sa_raw_mean": 0.3731741189956665,
   "surprise": 0.449885750412941,
   "vjs": 242.03553253173828,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.83,
   "vp2_pc_mean": 3.96,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.74,
   "pc_minus_base": -0.02,
   "pc_raw_minus_base": -0.00259185791015625,
   "pc_win_tie_loss_vs_base": [
    8,
    82,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    39,
    33,
    28
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.029218978881835937,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    36,
    31,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.18,
   "sa": 0.46,
   "pc_raw_mean": 0.273763427734375,
   "sa_raw_mean": 0.418672947883606,
   "surprise": 0.4728550088405609,
   "vjs": 700.2671161651612,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.97,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.72,
   "pc_minus_base": -0.01,
   "pc_raw_minus_base": -0.00798583984375,
   "pc_win_tie_loss_vs_base": [
    2,
    95,
    3
   ],
   "pc_raw_win_tie_loss_vs_base": [
    9,
    78,
    13
   ],
   "pc_minus_wmreward": 0.01,
   "pc_raw_minus_wmreward": -0.00539398193359375,
   "sa_minus_base": 0.03,
   "sa_raw_minus_base": 0.016279850006103515,
   "sa_win_tie_loss_vs_base": [
    4,
    95,
    1
   ],
   "sa_raw_win_tie_loss_vs_base": [
    11,
    80,
    9
   ],
   "sa_minus_wmreward": 0.07,
   "sa_raw_minus_wmreward": 0.045498828887939456
  },
  "voe": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.15,
   "sa": 0.35,
   "pc_raw_mean": 0.25306121826171873,
   "sa_raw_mean": 0.35760711669921874,
   "surprise": 0.4579584687948227,
   "vjs": 264.6826554870606,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 3.89,
   "vp2_sa_ge4": 0.67,
   "vp2_pc_ge4": 0.68,
   "pc_minus_base": -0.04,
   "pc_raw_minus_base": -0.02868804931640625,
   "pc_win_tie_loss_vs_base": [
    6,
    84,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    31,
    42
   ],
   "pc_minus_wmreward": -0.02,
   "pc_raw_minus_wmreward": -0.02609619140625,
   "sa_minus_base": -0.08,
   "sa_raw_minus_base": -0.04478598117828369,
   "sa_win_tie_loss_vs_base": [
    5,
    82,
    13
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    30,
    36
   ],
   "sa_minus_wmreward": -0.04,
   "sa_raw_minus_wmreward": -0.015567002296447753
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first"
 }
}
- GPU-h: 18.00
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-12-01T06:32:22Z — 예
- 결론: 구축 예 (arm base wmreward vjs voe aprx_top1; 판정은 offline 본 실험) | base: PC 0.190 SA 0.430 (PC−base 0.000, PC 승·무·패 [0, 100, 0]), surprise 0.473, VJS 652.651 | wmreward: PC 0.170 SA 0.390 (PC−base -0.020, PC 승·무·패 [8, 82, 10]), surprise 0.450, VJS 242.036 | vjs: PC 0.180 SA 0.460 (PC−base -0.010, PC 승·무·패 [2, 95, 3]), surprise 0.473, VJS 700.267 | voe: PC 0.150 SA 0.350 (PC−base -0.040, PC 승·무·패 [6, 84, 10]), surprise 0.458, VJS 264.683 | aprx_top1: PC 0.080 SA 0.420 (PC−base -0.110, PC 승·무·패 [3, 83, 14]), surprise 0.480, VJS 398.767
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.19,
   "sa": 0.43,
   "pc_raw_mean": 0.281749267578125,
   "sa_raw_mean": 0.40239309787750244,
   "surprise": 0.4728016257286072,
   "vjs": 652.6512917327881,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.0,
   "vp2_sa_ge4": 0.64,
   "vp2_pc_ge4": 0.73,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_minus_wmreward": 0.02,
   "pc_raw_minus_wmreward": 0.00259185791015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.029218978881835937
  },
  "wmreward": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.17,
   "sa": 0.39,
   "pc_raw_mean": 0.27915740966796876,
   "sa_raw_mean": 0.3731741189956665,
   "surprise": 0.449885750412941,
   "vjs": 242.03553253173828,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.83,
   "vp2_pc_mean": 3.96,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.74,
   "pc_minus_base": -0.02,
   "pc_raw_minus_base": -0.00259185791015625,
   "pc_win_tie_loss_vs_base": [
    8,
    82,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    39,
    33,
    28
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.029218978881835937,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    36,
    31,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.18,
   "sa": 0.46,
   "pc_raw_mean": 0.273763427734375,
   "sa_raw_mean": 0.418672947883606,
   "surprise": 0.4728550088405609,
   "vjs": 700.2671161651612,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.97,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.72,
   "pc_minus_base": -0.01,
   "pc_raw_minus_base": -0.00798583984375,
   "pc_win_tie_loss_vs_base": [
    2,
    95,
    3
   ],
   "pc_raw_win_tie_loss_vs_base": [
    9,
    78,
    13
   ],
   "pc_minus_wmreward": 0.01,
   "pc_raw_minus_wmreward": -0.00539398193359375,
   "sa_minus_base": 0.03,
   "sa_raw_minus_base": 0.016279850006103515,
   "sa_win_tie_loss_vs_base": [
    4,
    95,
    1
   ],
   "sa_raw_win_tie_loss_vs_base": [
    11,
    80,
    9
   ],
   "sa_minus_wmreward": 0.07,
   "sa_raw_minus_wmreward": 0.045498828887939456
  },
  "voe": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.15,
   "sa": 0.35,
   "pc_raw_mean": 0.25306121826171873,
   "sa_raw_mean": 0.35760711669921874,
   "surprise": 0.4579584687948227,
   "vjs": 264.6826554870606,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 3.89,
   "vp2_sa_ge4": 0.67,
   "vp2_pc_ge4": 0.68,
   "pc_minus_base": -0.04,
   "pc_raw_minus_base": -0.02868804931640625,
   "pc_win_tie_loss_vs_base": [
    6,
    84,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    31,
    42
   ],
   "pc_minus_wmreward": -0.02,
   "pc_raw_minus_wmreward": -0.02609619140625,
   "sa_minus_base": -0.08,
   "sa_raw_minus_base": -0.04478598117828369,
   "sa_win_tie_loss_vs_base": [
    5,
    82,
    13
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    30,
    36
   ],
   "sa_minus_wmreward": -0.04,
   "sa_raw_minus_wmreward": -0.015567002296447753
  },
  "aprx_top1": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.08,
   "sa": 0.42,
   "pc_raw_mean": 0.22764617919921876,
   "sa_raw_mean": 0.4030334520339966,
   "surprise": 0.47994150936603547,
   "vjs": 398.7669206237793,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.87,
   "vp2_pc_mean": 3.81,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.63,
   "pc_minus_base": -0.11,
   "pc_raw_minus_base": -0.05410308837890625,
   "pc_win_tie_loss_vs_base": [
    3,
    83,
    14
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    27,
    46
   ],
   "pc_minus_wmreward": -0.09,
   "pc_raw_minus_wmreward": -0.05151123046875,
   "sa_minus_base": -0.01,
   "sa_raw_minus_base": 0.0006403541564941407,
   "sa_win_tie_loss_vs_base": [
    6,
    87,
    7
   ],
   "sa_raw_win_tie_loss_vs_base": [
    41,
    31,
    28
   ],
   "sa_minus_wmreward": 0.03,
   "sa_raw_minus_wmreward": 0.029859333038330077
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first",
  "aprx_top1": "argmax(sign·S_1), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first"
 }
}
- GPU-h: 0.39
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-12-01T07:10:59Z — 예
- 결론: 구축 예 (arm base wmreward vjs voe aprx_top1 aprx_top2 aprx_top4; 판정은 offline 본 실험) | base: PC 0.190 SA 0.430 (PC−base 0.000, PC 승·무·패 [0, 100, 0]), surprise 0.473, VJS 652.651 | wmreward: PC 0.170 SA 0.390 (PC−base -0.020, PC 승·무·패 [8, 82, 10]), surprise 0.450, VJS 242.036 | vjs: PC 0.180 SA 0.460 (PC−base -0.010, PC 승·무·패 [2, 95, 3]), surprise 0.473, VJS 700.267 | voe: PC 0.150 SA 0.350 (PC−base -0.040, PC 승·무·패 [6, 84, 10]), surprise 0.458, VJS 264.683 | aprx_top1: PC 0.080 SA 0.420 (PC−base -0.110, PC 승·무·패 [3, 83, 14]), surprise 0.480, VJS 398.767 | aprx_top2: PC 0.080 SA 0.390 (PC−base -0.110, PC 승·무·패 [3, 83, 14]), surprise 0.480, VJS 457.932 | aprx_top4: PC 0.100 SA 0.420 (PC−base -0.090, PC 승·무·패 [3, 85, 12]), surprise 0.479, VJS 479.579
- 판정 기준: 구축 예 = 모든 arm (base·wmreward·vjs + B24_APRX_KS 의 aprx_top<k>, 기본 aprx_top1) 의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.19,
   "sa": 0.43,
   "pc_raw_mean": 0.281749267578125,
   "sa_raw_mean": 0.40239309787750244,
   "surprise": 0.4728016257286072,
   "vjs": 652.6512917327881,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.0,
   "vp2_sa_ge4": 0.64,
   "vp2_pc_ge4": 0.73,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_minus_wmreward": 0.02,
   "pc_raw_minus_wmreward": 0.00259185791015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.029218978881835937
  },
  "wmreward": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.17,
   "sa": 0.39,
   "pc_raw_mean": 0.27915740966796876,
   "sa_raw_mean": 0.3731741189956665,
   "surprise": 0.449885750412941,
   "vjs": 242.03553253173828,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.83,
   "vp2_pc_mean": 3.96,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.74,
   "pc_minus_base": -0.02,
   "pc_raw_minus_base": -0.00259185791015625,
   "pc_win_tie_loss_vs_base": [
    8,
    82,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    39,
    33,
    28
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.029218978881835937,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    36,
    31,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.18,
   "sa": 0.46,
   "pc_raw_mean": 0.273763427734375,
   "sa_raw_mean": 0.418672947883606,
   "surprise": 0.4728550088405609,
   "vjs": 700.2671161651612,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.97,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.72,
   "pc_minus_base": -0.01,
   "pc_raw_minus_base": -0.00798583984375,
   "pc_win_tie_loss_vs_base": [
    2,
    95,
    3
   ],
   "pc_raw_win_tie_loss_vs_base": [
    9,
    78,
    13
   ],
   "pc_minus_wmreward": 0.01,
   "pc_raw_minus_wmreward": -0.00539398193359375,
   "sa_minus_base": 0.03,
   "sa_raw_minus_base": 0.016279850006103515,
   "sa_win_tie_loss_vs_base": [
    4,
    95,
    1
   ],
   "sa_raw_win_tie_loss_vs_base": [
    11,
    80,
    9
   ],
   "sa_minus_wmreward": 0.07,
   "sa_raw_minus_wmreward": 0.045498828887939456
  },
  "voe": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.15,
   "sa": 0.35,
   "pc_raw_mean": 0.25306121826171873,
   "sa_raw_mean": 0.35760711669921874,
   "surprise": 0.4579584687948227,
   "vjs": 264.6826554870606,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 3.89,
   "vp2_sa_ge4": 0.67,
   "vp2_pc_ge4": 0.68,
   "pc_minus_base": -0.04,
   "pc_raw_minus_base": -0.02868804931640625,
   "pc_win_tie_loss_vs_base": [
    6,
    84,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    31,
    42
   ],
   "pc_minus_wmreward": -0.02,
   "pc_raw_minus_wmreward": -0.02609619140625,
   "sa_minus_base": -0.08,
   "sa_raw_minus_base": -0.04478598117828369,
   "sa_win_tie_loss_vs_base": [
    5,
    82,
    13
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    30,
    36
   ],
   "sa_minus_wmreward": -0.04,
   "sa_raw_minus_wmreward": -0.015567002296447753
  },
  "aprx_top1": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.08,
   "sa": 0.42,
   "pc_raw_mean": 0.22764617919921876,
   "sa_raw_mean": 0.4030334520339966,
   "surprise": 0.47994150936603547,
   "vjs": 398.7669206237793,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.87,
   "vp2_pc_mean": 3.81,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.63,
   "pc_minus_base": -0.11,
   "pc_raw_minus_base": -0.05410308837890625,
   "pc_win_tie_loss_vs_base": [
    3,
    83,
    14
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    27,
    46
   ],
   "pc_minus_wmreward": -0.09,
   "pc_raw_minus_wmreward": -0.05151123046875,
   "sa_minus_base": -0.01,
   "sa_raw_minus_base": 0.0006403541564941407,
   "sa_win_tie_loss_vs_base": [
    6,
    87,
    7
   ],
   "sa_raw_win_tie_loss_vs_base": [
    41,
    31,
    28
   ],
   "sa_minus_wmreward": 0.03,
   "sa_raw_minus_wmreward": 0.029859333038330077
  },
  "aprx_top2": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.08,
   "sa": 0.39,
   "pc_raw_mean": 0.22410888671875,
   "sa_raw_mean": 0.3882035207748413,
   "surprise": 0.4802219033241272,
   "vjs": 457.9321984863281,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.87,
   "vp2_pc_mean": 3.82,
   "vp2_sa_ge4": 0.66,
   "vp2_pc_ge4": 0.65,
   "pc_minus_base": -0.11,
   "pc_raw_minus_base": -0.057640380859375,
   "pc_win_tie_loss_vs_base": [
    3,
    83,
    14
   ],
   "pc_raw_win_tie_loss_vs_base": [
    22,
    30,
    48
   ],
   "pc_minus_wmreward": -0.09,
   "pc_raw_minus_wmreward": -0.05504852294921875,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.014189577102661133,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    33,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.015029401779174804
  },
  "aprx_top4": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.1,
   "sa": 0.42,
   "pc_raw_mean": 0.23295166015625,
   "sa_raw_mean": 0.4068660593032837,
   "surprise": 0.47851283133029937,
   "vjs": 479.5787869262695,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.86,
   "vp2_sa_ge4": 0.68,
   "vp2_pc_ge4": 0.67,
   "pc_minus_base": -0.09,
   "pc_raw_minus_base": -0.048797607421875,
   "pc_win_tie_loss_vs_base": [
    3,
    85,
    12
   ],
   "pc_raw_win_tie_loss_vs_base": [
    23,
    32,
    45
   ],
   "pc_minus_wmreward": -0.07,
   "pc_raw_minus_wmreward": -0.04620574951171875,
   "sa_minus_base": -0.01,
   "sa_raw_minus_base": 0.00447296142578125,
   "sa_win_tie_loss_vs_base": [
    7,
    85,
    8
   ],
   "sa_raw_win_tie_loss_vs_base": [
    35,
    33,
    32
   ],
   "sa_minus_wmreward": 0.03,
   "sa_raw_minus_wmreward": 0.033691940307617185
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first",
  "aprx_top1": "argmax(sign·S_1), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first",
  "aprx_top2": "argmax(sign·S_2), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first",
  "aprx_top4": "argmax(sign·S_4), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first"
 }
}
- GPU-h: 0.64
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`

## [online] vjs_bon_matches_wmreward_bon_100prompt_fullcfg: WMReward 재현·VJS reward 교체 main table prompt 100 (본 config) (vjs_bon_matches_wmreward_bon_100prompt_fullcfg) — 같은 후보 묶음의 Best-of-N (prompt 100 × seed 1): 후보 0 · WMReward (공식) · 정확 VJS · 근사 top-1 VJS reward, VideoPhy·VideoPhy-2 SA·PC — 2026-12-02T03:47:24Z — 예
- 결론: 구축 예 (arm base wmreward vjs voe pc_oracle aprx_top1 aprx_top2 aprx_top4; 판정은 offline 본 실험) | base: PC 0.190 SA 0.430 (PC−base 0.000, PC 승·무·패 [0, 100, 0]), surprise 0.473, VJS 652.651 | wmreward: PC 0.170 SA 0.390 (PC−base -0.020, PC 승·무·패 [8, 82, 10]), surprise 0.450, VJS 242.036 | vjs: PC 0.180 SA 0.460 (PC−base -0.010, PC 승·무·패 [2, 95, 3]), surprise 0.473, VJS 700.267 | voe: PC 0.150 SA 0.350 (PC−base -0.040, PC 승·무·패 [6, 84, 10]), surprise 0.458, VJS 264.683 | pc_oracle: PC 0.350 SA 0.430 (PC−base 0.160, PC 승·무·패 [16, 84, 0]), surprise 0.469, VJS 306.864 | aprx_top1: PC 0.080 SA 0.420 (PC−base -0.110, PC 승·무·패 [3, 83, 14]), surprise 0.480, VJS 398.767 | aprx_top2: PC 0.080 SA 0.390 (PC−base -0.110, PC 승·무·패 [3, 83, 14]), surprise 0.480, VJS 457.932 | aprx_top4: PC 0.100 SA 0.420 (PC−base -0.090, PC 승·무·패 [3, 85, 12]), surprise 0.479, VJS 479.579
- 판정 기준: 구축 예 = base·wmreward·vjs 와 B24_ARMS (또는 B24_APRX_KS) 로 고른 arm 모두의 선택·VideoPhy·표가 모든 slot 에 있음; 비교는 표의 vjs − wmreward PC 짝 차
- 값: {
 "arms": {
  "base": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.19,
   "sa": 0.43,
   "pc_raw_mean": 0.281749267578125,
   "sa_raw_mean": 0.40239309787750244,
   "surprise": 0.4728016257286072,
   "vjs": 652.6512917327881,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.0,
   "vp2_sa_ge4": 0.64,
   "vp2_pc_ge4": 0.73,
   "pc_minus_base": 0.0,
   "pc_raw_minus_base": 0.0,
   "pc_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "pc_minus_wmreward": 0.02,
   "pc_raw_minus_wmreward": 0.00259185791015625,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.0,
   "sa_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_raw_win_tie_loss_vs_base": [
    0,
    100,
    0
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.029218978881835937
  },
  "wmreward": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.17,
   "sa": 0.39,
   "pc_raw_mean": 0.27915740966796876,
   "sa_raw_mean": 0.3731741189956665,
   "surprise": 0.449885750412941,
   "vjs": 242.03553253173828,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.83,
   "vp2_pc_mean": 3.96,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.74,
   "pc_minus_base": -0.02,
   "pc_raw_minus_base": -0.00259185791015625,
   "pc_win_tie_loss_vs_base": [
    8,
    82,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    39,
    33,
    28
   ],
   "pc_minus_wmreward": 0.0,
   "pc_raw_minus_wmreward": 0.0,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.029218978881835937,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    36,
    31,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.0
  },
  "vjs": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.18,
   "sa": 0.46,
   "pc_raw_mean": 0.273763427734375,
   "sa_raw_mean": 0.418672947883606,
   "surprise": 0.4728550088405609,
   "vjs": 700.2671161651612,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.97,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.72,
   "pc_minus_base": -0.01,
   "pc_raw_minus_base": -0.00798583984375,
   "pc_win_tie_loss_vs_base": [
    2,
    95,
    3
   ],
   "pc_raw_win_tie_loss_vs_base": [
    9,
    78,
    13
   ],
   "pc_minus_wmreward": 0.01,
   "pc_raw_minus_wmreward": -0.00539398193359375,
   "sa_minus_base": 0.03,
   "sa_raw_minus_base": 0.016279850006103515,
   "sa_win_tie_loss_vs_base": [
    4,
    95,
    1
   ],
   "sa_raw_win_tie_loss_vs_base": [
    11,
    80,
    9
   ],
   "sa_minus_wmreward": 0.07,
   "sa_raw_minus_wmreward": 0.045498828887939456
  },
  "voe": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.15,
   "sa": 0.35,
   "pc_raw_mean": 0.25306121826171873,
   "sa_raw_mean": 0.35760711669921874,
   "surprise": 0.4579584687948227,
   "vjs": 264.6826554870606,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 3.89,
   "vp2_sa_ge4": 0.67,
   "vp2_pc_ge4": 0.68,
   "pc_minus_base": -0.04,
   "pc_raw_minus_base": -0.02868804931640625,
   "pc_win_tie_loss_vs_base": [
    6,
    84,
    10
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    31,
    42
   ],
   "pc_minus_wmreward": -0.02,
   "pc_raw_minus_wmreward": -0.02609619140625,
   "sa_minus_base": -0.08,
   "sa_raw_minus_base": -0.04478598117828369,
   "sa_win_tie_loss_vs_base": [
    5,
    82,
    13
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    30,
    36
   ],
   "sa_minus_wmreward": -0.04,
   "sa_raw_minus_wmreward": -0.015567002296447753
  },
  "pc_oracle": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.35,
   "sa": 0.43,
   "pc_raw_mean": 0.39685546875,
   "sa_raw_mean": 0.41374287247657776,
   "surprise": 0.469358726143837,
   "vjs": 306.86445274353025,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.85,
   "vp2_pc_mean": 4.18,
   "vp2_sa_ge4": 0.62,
   "vp2_pc_ge4": 0.83,
   "pc_minus_base": 0.16,
   "pc_raw_minus_base": 0.115106201171875,
   "pc_win_tie_loss_vs_base": [
    16,
    84,
    0
   ],
   "pc_raw_win_tie_loss_vs_base": [
    64,
    36,
    0
   ],
   "pc_minus_wmreward": 0.18,
   "pc_raw_minus_wmreward": 0.11769805908203125,
   "sa_minus_base": 0.0,
   "sa_raw_minus_base": 0.011349774599075317,
   "sa_win_tie_loss_vs_base": [
    8,
    84,
    8
   ],
   "sa_raw_win_tie_loss_vs_base": [
    33,
    37,
    30
   ],
   "sa_minus_wmreward": 0.04,
   "sa_raw_minus_wmreward": 0.040568753480911254
  },
  "aprx_top1": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.08,
   "sa": 0.42,
   "pc_raw_mean": 0.22764617919921876,
   "sa_raw_mean": 0.4030334520339966,
   "surprise": 0.47994150936603547,
   "vjs": 398.7669206237793,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.87,
   "vp2_pc_mean": 3.81,
   "vp2_sa_ge4": 0.65,
   "vp2_pc_ge4": 0.63,
   "pc_minus_base": -0.11,
   "pc_raw_minus_base": -0.05410308837890625,
   "pc_win_tie_loss_vs_base": [
    3,
    83,
    14
   ],
   "pc_raw_win_tie_loss_vs_base": [
    27,
    27,
    46
   ],
   "pc_minus_wmreward": -0.09,
   "pc_raw_minus_wmreward": -0.05151123046875,
   "sa_minus_base": -0.01,
   "sa_raw_minus_base": 0.0006403541564941407,
   "sa_win_tie_loss_vs_base": [
    6,
    87,
    7
   ],
   "sa_raw_win_tie_loss_vs_base": [
    41,
    31,
    28
   ],
   "sa_minus_wmreward": 0.03,
   "sa_raw_minus_wmreward": 0.029859333038330077
  },
  "aprx_top2": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.08,
   "sa": 0.39,
   "pc_raw_mean": 0.22410888671875,
   "sa_raw_mean": 0.3882035207748413,
   "surprise": 0.4802219033241272,
   "vjs": 457.9321984863281,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.87,
   "vp2_pc_mean": 3.82,
   "vp2_sa_ge4": 0.66,
   "vp2_pc_ge4": 0.65,
   "pc_minus_base": -0.11,
   "pc_raw_minus_base": -0.057640380859375,
   "pc_win_tie_loss_vs_base": [
    3,
    83,
    14
   ],
   "pc_raw_win_tie_loss_vs_base": [
    22,
    30,
    48
   ],
   "pc_minus_wmreward": -0.09,
   "pc_raw_minus_wmreward": -0.05504852294921875,
   "sa_minus_base": -0.04,
   "sa_raw_minus_base": -0.014189577102661133,
   "sa_win_tie_loss_vs_base": [
    5,
    86,
    9
   ],
   "sa_raw_win_tie_loss_vs_base": [
    34,
    33,
    33
   ],
   "sa_minus_wmreward": 0.0,
   "sa_raw_minus_wmreward": 0.015029401779174804
  },
  "aprx_top4": {
   "n_slots": 100,
   "n_scored": 100,
   "pc": 0.1,
   "sa": 0.42,
   "pc_raw_mean": 0.23295166015625,
   "sa_raw_mean": 0.4068660593032837,
   "surprise": 0.47851283133029937,
   "vjs": 479.5787869262695,
   "vp2_n_scored": 100,
   "vp2_sa_mean": 3.88,
   "vp2_pc_mean": 3.86,
   "vp2_sa_ge4": 0.68,
   "vp2_pc_ge4": 0.67,
   "pc_minus_base": -0.09,
   "pc_raw_minus_base": -0.048797607421875,
   "pc_win_tie_loss_vs_base": [
    3,
    85,
    12
   ],
   "pc_raw_win_tie_loss_vs_base": [
    23,
    32,
    45
   ],
   "pc_minus_wmreward": -0.07,
   "pc_raw_minus_wmreward": -0.04620574951171875,
   "sa_minus_base": -0.01,
   "sa_raw_minus_base": 0.00447296142578125,
   "sa_win_tie_loss_vs_base": [
    7,
    85,
    8
   ],
   "sa_raw_win_tie_loss_vs_base": [
    35,
    33,
    32
   ],
   "sa_minus_wmreward": 0.03,
   "sa_raw_minus_wmreward": 0.033691940307617185
  }
 },
 "metric": "pc·sa = VideoPhy 점수 ≥ 0.5 비율 (공식 집계), *_minus_base = 같은 slot 의 통과 여부 차 평균, *_raw_* = 원점수; vp2_* = VideoPhy-2 AutoRater (1–5) 평균·≥4 비율 (parse 실패 0 포함, 공식 집계)",
 "rules": {
  "base": "후보 0",
  "wmreward": "np.argmin(surprise) (generator_i2v_multinode.py rejection; ties -> first candidate)",
  "vjs": "argmax(sign·VJS), ties -> first",
  "voe": "argmax(VoE surprise 점수 = 후보 묶음 전체 rank 평균 of −max surprise, context 4·8·12), ties -> first",
  "pc_oracle": "argmax(후보 VideoPhy PC 원점수), ties -> first (oracle 상한; VideoPhy PC 칸은 순환)",
  "aprx_top1": "argmax(sign·S_1), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first",
  "aprx_top2": "argmax(sign·S_2), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first",
  "aprx_top4": "argmax(sign·S_4), S_k = Σ_(i≤k) log max(σ_i, 1e-6), ties -> first"
 }
}
- GPU-h: 0.81
- 결과: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/vjs_bon_matches_wmreward_bon_100prompt_fullcfg/eval/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.json`
