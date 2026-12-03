# 방법 사슬 대 code — truncated VJS 대 full VJS (261201 meeting TODO "[vd_jepa: main] leading sgv", 2026-11-25)

사용자 원문: "Leading sgv 로 구한 truncated vjs 가 오히려 full vjs 보다 physical plausible 을 더 잘 설명한다" 를 명시적으로 보이는 실험,
"(중요) Full vjs <<< truncated vjs", "leading sgv → physical signal (why) (실제 wmreward)", "확률이 높은 게 ↔ 물리적으로 말이 되는가? (아닐 수 있음)",
tip "통계적으로 유의미한지 언제나 점검 (p<0.05)".

진입: `shells/<online|offline>/exp_add/vjs_phy/truncated_vjs_beats_full_vjs.sh` → 몸통 `shells/others/physical_aware/truncated_vjs_body.sh`,
python `utils_local/physical_aware/truncated_vjs.py` (새), 공유 top-k `utils_local/jepa_score/sv_trunc.py` (새), 결과 key = 실험 이름.
비교 B 입력 측정: `shells/<online|offline>/exp_add/vjs_phy/leading_sgv_intphys2_pairs.sh` (새, leading_sgv_body.sh 재사용, `sgv_order pick --pairs 1`).

| 사슬 | code | 맞음 |
|---|---|---|
| 주장 (미리 정함): top-k (k=1,2,4,8,16) truncated VJS 가 full VJS 보다 물리 타당성과 더 강하게 맞는다 | 진입 shell 머리말·`truncated_vjs.DEFINITION`, `TV_KS=1,2,4,8,16` | ✓ |
| 입력: leading sgv 100 (OpenVid 100, IntPhys 2) 의 영상별 sv 전체·VideoPhy PC | `TV_LS_KEY` (online 기본 `leading_sgv_orders_like_pc_a6000_n100`) 의 `record/<ds>/{list.csv, vjs/sv/, clips/}`, `eval/<ds>/videophy/videophy_per_video.csv` | ✓ |
| top-k 는 저장된 SV 에서 CPU 로, 공유 함수 | `jepa_score.sv_trunc.truncated_vjs` (= 옛 `sgv_order.approx`, 지금 alias); "Full VJS vs PC correlation" thread 의 `proxy_pc_spearman.py` 는 `sgv_order.approx` 를 import → 같은 함수 | ✓ |
| 생성 DB 100 (100 prompt × seed 1): 그 thread 결과 경로를 인자로만 | `TV_GEN_SCORES`·`TV_GEN_VIDEOPHY` (+ `TV_GEN_LIST`·`TV_GEN_WMREWARD`·`TV_GEN_MOTION`·`TV_GEN_VIDEOS`); 머리말에 DB100 경로 예 | ✓ |
| 점수 방향: 기존 규칙 그대로 | VJS 클수록 타당 (`b21_corr.DEFINITION`, sgv_order 표 그대로), WMReward reward = −surprise (`b21_corr.read_wmreward` 와 같음). 시험 `test_wmreward_direction` | ✓ |
| Full 은 measure score | `read_scores` + sv 로 다시 계산한 `full_vjs` 와 상대 1e-4 안에서 같아야 함 (다르면 exit 3) | ✓ |
| 비교 A: 세 DB 각각 Spearman ρ(score, PC) | `analyse` → `rho`, `rho_p` | ✓ |
| Δρ_k paired bootstrap 10,000 · seed 고정 · 95 % CI · 단측 p | CI = `boot_rhos` (영상 단위; `scene` 이 있으면 장면 cluster) `d_rho_lo/hi`. 단측 p 는 같은 cluster bootstrap 분포를 관측값만큼 옮긴 H0 분포의 `p_boot0` (Hall & Wilson 1991; Codex sv r3·r4 — 처음 쓴 '0 이하 비율' 은 H0 분포가 아니고, 순열 (점수 맞바꿈) 은 상관 동등 H0 와 다름), 독립 단위 < 10 이면 없음 | ✓ |
| 공통 변수 하나를 공유하는 상관 비교 표준 검정 (출처) | Williams t (Williams 1959 JRSS-B 21:396; Steiger 1980 Psychol Bull 87:245 식 (7)), 순위에 적용, df n−3, 단측 | ✓ |
| k 5 개 Holm | `holm_p_boot0`, `holm_p_williams` (Holm 1979; 검정 불가도 p=1 로 5 가설) | ✓ |
| 비교 B: 같은 장면 Possible·Impossible 짝 (장면 100 × 짝 2 옵션; 기본 목록 그대로) | `sgv_order pick --pairs 1` (기본 0), body `LS_IP_PAIRS` (기본 0 → 옛 condition.txt 그대로), 새 측정 shell `leading_sgv_intphys2_pairs.sh` | ✓ |
| 짝 정답률 (Possible 을 더 높게), trunc_k 대 full McNemar (exact) → 동점 때문에 짝 부호 뒤집기 순열 (`p_pair_perm`, 동점 없으면 McNemar exact 와 같음) | `pair_acc` (동점 0.5), `pair_sign_p` (우연 대비), `p_mcnemar` (단측)·`p_mcnemar_2s`, Holm | ✓ |
| AUROC 차이 DeLong | `delong` (DeLong 1988), `p_delong`·`p_delong_2s`, Holm; 짝 비독립 보완으로 장면 cluster bootstrap ΔAUROC CI | ✓ |
| 선택 편향 방지: k 는 OpenVid 로 고르고 검정은 IntPhys 2·생성 DB (또는 k 전부 Holm), 둘 다 표에 | `table --select_db openvid`: `is_selected`·`sel_role`·`sig_sel_boot0` (고른 k, 보정 없음; 같은 원천 DB 는 same_family 로 뺌) + `holm_*`·`sig_holm_*` | ✓ |
| why (1) 상위 k 에너지 비율과 PC 상관 | `energy_mean`, `energy_rho` (σ_1..k² / Σσ²; `sv_trunc.topk_energy`) | ✓ |
| why (2) trunc_k·full 과 WMReward 상관 (값이 있는 DB 만) | `rho_wm`; WMReward 행 (ρ, 짝 정답률, AUROC). 공개 DB 는 `TV_WM_KEY` (기본 DB100 실험) 의 `record/<db>/wmreward/scores.jsonl` 이 있을 때 | ✓ |
| why (3) 움직임 통제 partial ρ(score, PC \| 움직임) | `prho_pc_given_motion` (순위 Pearson 1 차 partial, df n−3), `rho_motion`. 움직임 = `TV_*_MOTION` (b5_metrics u_mag, valid_frac ≥ 0.05) 또는 `truncated_vjs motion` (VJS 구간 영상의 이웃 frame 평균 절대 밝기 차, CPU) | ✓ (아래 한계) |
| 출력: results/ eval/ record/, 표 csv (DB × 점수 행 / 열 ρ, Δρ CI, p, Holm p, 짝 정답률, McNemar p, AUROC) | `results/truncated_vjs_beats_full_vjs.{csv,json}`, `eval/<db>/truncvjs_{rows,videos}.csv·truncvjs_metrics.json·conf.json`, `record/<db>/motion.jsonl`, `record/stage_times.csv` | ✓ |
| batch + resume | 움직임: `--batch_size` process 로 batch 마다 기록, 같은 영상 지문이면 건너뜀. db: `conf.json` (입력 sha·설정·code sha) 이 같으면 건너뜀. bootstrap `--boot_batch` | ✓ |
| ori 폴더 이름 하드코딩 금지 | 경로는 `wd_analysis`·`ROOT`, python 은 인자 경로만 | ✓ |
| 가짜 작은 입력으로 pytest·DRY_RUN | `utils_local/check/tests/physical_aware/test_truncated_vjs.py` (합성 sv·PC·짝) + 합성 입력으로 body 끝까지 한 번 (그 뒤 지움); DRY_RUN online·offline exit 0, check_layout 위반 0 | ✓ |

## 한계·메모
- 움직임: 기본은 밝기 차 (광류 아님). b5_metrics 의 u_mag (LPMC 광류) 가 있는 DB 는 `TV_*_MOTION` 으로 그것을 줌. 생성 DB 는 u_mag 를 권장.
- Williams t 와 DeLong 은 영상 독립을 가정 → IntPhys 2 짝 DB 에서는 참고값, 주 판단은 장면 cluster bootstrap (Δρ) 과 McNemar (짝 단위).
- bootstrap 단측 p 는 percentile 식 (Efron & Tibshirani 1993); Δρ 분포의 0 이하 비율.
- 공개 DB 의 WMReward 는 DB100 실험 (TV_WM_KEY) 이 그 영상에 잰 값을 빌려 씀; 짝 DB 영상에는 없음 (why 2 는 그 DB 에서 빠짐).
- IntPhys 2 짝 측정은 GPU 약 13 h (200 영상 × 236 s, A6000 T16). 11-26 18:00 KST 서버 반납 전에는 돌리지 않음.

## Codex (gpt-6.1-terra · ultra, 원문 `research_log/physical_aware/review/codex_truncated_vjs_r{1..6}.md`)
- r1 MAJOR 6·MINOR 4 → 고침: 짝 DB AUROC 차이를 Obuchowski (1997) cluster 분산으로, 분산 0 이면 검정 불가, 장면이 묶인 DB 의 영상 독립 p 는 참고값 + 장면 cluster bootstrap p_rho_boot,
  실패·입력 누락 때 옛 결과 지움, k 를 고를 DB 가 없으면 멈춤, offline 입력 key (`leading_sgv_orders_like_pc_n100`, 새 offline 측정 shell), 입력 condition.txt 검증, motion 이어 하기 (전체 sha·끊긴 줄), sv 검증, boot_batch ≥ 1.
- r2 MAJOR 5·MINOR 1 → MAJOR 고침: label 형식 검증 (AUROC 에서 뺌), ΔAUROC·CI 는 검정과 따로, WMReward 출처 대조 (open_db·on vjs clip·clips.json 보다 나중), 판정 문구, `TODO_RUN_DIR` 무시. MINOR (공통 초기화의 ~/.cache·~/tmp) 는 모든 shell 공통이라 안 고침.
- r3 MAJOR 4 → 고침: 같은 원천 (family) DB 는 고른 k 의 독립 검정에서 뺌 (same_family), Holm 은 검정 불가도 p = 1 로 5 가설 유지, 실제 표본 수·짝 수 검증 (TV_EXPECT_*), sgv_order 표는 짝 목록이면 영상 독립 p 를 비움.
- r4 MAJOR 4·MINOR 1 → 고침: 짝은 같은 pair 번호만 (아니면 멈춤), PC 0–1 검증, sgv_order 표도 score 대 sv 다시 계산 대조 (실측 10 개 데이터 상대 차 ≤ 2.2e-7), 입력 seed·fps 검증, CPU 분석 GPU_N=0.
- r5 MAJOR 2 → 고침: motion 값이 없는 영상이 있으면 실패, 입력 파일에서 다른 영상이 같은 이름 (stem) 이면 멈춤.
- r6: **문제 없음 (VERDICT READY; 0 CRITICAL · 0 MAJOR · 0 MINOR)**.
- 시험: test_truncated_vjs · test_sgv_order · test_proxy_pc_spearman 32 개 통과, DRY_RUN online·offline exit 0, check_layout 위반 0. 합성 입력으로 몸통 끝까지 (설정 맞음 exit 0 / 설정·표본 수 다름 exit 2 / WMReward 출처 맞음·다름) 확인 후 흔적 지움.

## sv_trunc 추가 수정 (db100 thread Codex r3 지적 → 우리 Codex `codex_sv_trunc_r{1,2,3,…}.md`)
- sv 파일 이름은 measure.py 규칙 그대로 (이미 저장된 sv·이어 하기 호환, 시험으로 같음 확인) + `check_sv_names(ids)` 로 겹침 거부; k 정수·eps 양수 검증; energy 는 최댓값으로 나눠 overflow 방지.
- sv r1: sgv_order PC 파일 이름 겹침 거부·옛 표 먼저 지움, truncated_vjs cluster 이름공간 분리·stem 겹침 때 옛 결과 지움. measure.py 지적 (완료 판정·shard lock·source 경로·limit) 은 공용 측정 code 라 이번에 안 고침 (svcheck 가 score-있고-sv-없음 을 막음).
- sv r2: clip 구간 frame 수 검증 (`--allow_short`, body `LS_CLIP_ALLOW_SHORT`), clip 이어 하기 out_sha 대조 (옛 manifest 는 다시 인코딩 없이 sha 채움), motion basename·stem 겹침 거부, 고른 k 가 없는 검증 DB 면 표 안 씀.
- sv r3: Δρ 주 검정을 H0 아래 분포로 (처음엔 paired 순열 → sv r4 지적으로 centered cluster bootstrap p_boot0, ρ>0 도 p_rho_boot0, 독립 단위 < 10 이면 p 없음); IntPhys 2 목록 모든 방식에 scene 기록; scene 일부 누락이면 멈춤; allow_short 로 만든 짧은 clip 을 엄격 모드 이어 하기에서 거부.
- sv r4: centered cluster bootstrap (위), one_per_scene 목록 (장면마다 하나) 은 비교 B 없이 완료 (짝 설계일 때만 짝 검증), 옛 clips.json (out_sha 없음) 은 원본에서 다시 인코딩.
- sv r6: 짝 비교를 부호 검정 → 짝지은 부호 뒤집기 순열 (Fisher–Pitman, Σd, 동점 0.5 크기 보존; 동점 없으면 McNemar exact 와 같음) 로, 열 이름 p_pair_perm·n_pairs_*_better·sig_holm_pair. MINOR (_todo.sh 가 lock 전에 log 를 씀) 는 공통 초기화라 안 고침.
- sv r7: sig_holm_pair 방향을 정답률 차 (d_pair_acc, Σd 와 같은 부호) 로, 양측 p (짝 순열·DeLong) 도 k 5 개 Holm. MINOR (공통 초기화 cache) 안 고침.
- sv r8: 몸통 두 개에서 WD_TOPIC=physical_aware 고정, --full_rtol 유한·0 이상. sv r9: db 단계 예외 때도 옛 결과 지움, sgv_order 표는 입력 읽기 전에 옛 표 지움. MINOR (online 공통 GPU_LOCK 이 ~/tmp) 는 이전 리뷰와 같은 이유 (공용 lock) 로 안 고침.
