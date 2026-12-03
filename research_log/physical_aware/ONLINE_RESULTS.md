# 주제 B (physical_aware) — 시나리오 3 online 결과 (RTX 4090, 2026-11-16)

online = 4090 24 GB 공용 서버, conda env `vd`, 아주 작은 config (code 가 결과 파일까지 도는지 확인). 판정 숫자는 참고용.
shell: `shells/online/physical_aware/run_<ID>.sh` (값 `_cfg.sh`, 몸통 `shells/others/physical_aware/`), 결과 `workdir/online/physical_aware/<ID>/`.
offline (H100 80GB) shell 은 `shells/offline/physical_aware/run_<ID>.sh` — bash -n·DRY_RUN 만 (H100 에서 시험 예정).
GPU 는 `$HOME/tmp/gpu4090.lock` 으로 주제 A 세션과 번갈아 씀.

## B1: 그룹별 VJS 측정 — 물리 타당·위반 video 집합과 JEPA-SCORE 측정

- 설정: IntPhys 2 Main 앞 2 scene = 4 짝 = 8 video (complete quartet 2), T=8 fps=4 center, BATCH 2 (첫 4 video 는 BATCH 1).
- 결과: 예 — score 타당 4 · 위반 4 / 목록 8. video 당 55.6–59.1 s, peak 5,212 MiB (batch 1) / 9,223 MiB (batch 2).
- resume: 8 video 중 6 개 뒤 measure 만 kill → `[measure] 6 done, 2 to do` → `[measure] 8 done, 0 to do`. kill 은 "중단" (exit 130) 으로 기록.
- 경로: `workdir/online/physical_aware/B1/` (B1.json, B1_list_Main.csv, B1_coverage_*.csv, B1_scores/Main_T=8_fps=4/).

## B2: 그룹별 점수 구분 확인 — JEPA Score 가 physical plausibility 와 대응하는가

- 설정: B1 의 8 video, CPU. 짝 차이 표·검정·그림 (`b2_pairs`) + 판정 (`b2_compare`) + eps 바닥 (`analyze floor`).
- 결과: 아니오 — complete scene 2 중 타당 > 위반 2 (부호 p 0.5), AUROC 0.562. 짝 4 개: +51.7, −22.9, −373.2, +544.7 (평균 +50.1, 부호 p 1.0, Wilcoxon p 0.875).
- resume: B1 score 보다 새 결과가 있으면 "이미 끝남" 으로 건너뜀 (FORCE=1 로 다시).
- 경로: `workdir/online/physical_aware/B2/` (B2.json, B2_detail.json, B2_pairs.{csv,json,png}, B2_floor/).

## B3: VJS 가중 reward LoRA — JEPA-SCORE 를 reward 로 한 LoRA (reward-weighted flow matching)

- 설정: Wan2.2-TI2V-5B (vd_pgml ckpt 읽기만), prompt 2 × seed 2 = 4 video, 256×448×17, NFE 20, LoRA rank 16 · 2 step · batch 2 · lr 1e-4, JEPA T=8 stride 2. FORCE=1 (B2 online 아니오).
- 결과: 아니오 (참고) — JEPA-SCORE 4 중 3 오름, 평균 +74.5, 부호 p 0.625.
- 시간·VRAM: 생성 9–19 s/video (batch 2) 11.3 GB, LoRA 0.9–3.4 s/step 10.7 GB, JEPA 58.6 s/video 9.2 GB.
- resume: `STOP_AFTER=1` → `[train] resume.pt 에서 이어감: step 1 다음부터` (생성·측정은 `4 done, 0 to do` 로 건너뜀).
- 경로: `workdir/online/physical_aware/B3/` (before_after.{csv,json,png}, weights.csv, lora/, gen_before/, gen_after/; 바로 보기 `videos_before_lora/`, `videos_after_lora/`).

## B3b: VJS 미분 LoRA (DRaFT) — JEPA-SCORE (js_gd 근사 rSVD top-k + envelope) 를 LoRA 에 직접 역전파 (DRaFT K=1)

- 설정: B3 와 같은 4 video, DRaFT 2 step · batch 1 · k=3 p=2 q=1 · sign +1 · lr 1e-4, transformer offload.
- 결과: 아니오 (참고) — 정확 JEPA-SCORE 4 중 1 오름, 평균 −68.3, 부호 p 0.625 (근사 S_k 를 올리도록 학습했지만 정확 score 는 내림).
- 시간·VRAM: step 15.0 s / 17.2 s, peak 14.3 / 14.5 GB. 1 회 비용 측정: gradient 부분 6–12 s · 10.9 GB (k=3–16), transformer+LoRA 역전파 0.4 s · 10.0 GB.
- resume: `DRAFT_STOP_AFTER=1` → `[draft] resume.pt 에서 이어감: step 1 다음부터`.
- 경로: `workdir/online/physical_aware/B3b/` (before_after.*, lora/train_log.csv, gen_after/, videos_after_lora/).

## B4: contrastive VJS reward LoRA — reward = score(v) − score(time-shuffle v)

- 설정: B3 와 같은 4 video·LoRA 설정, gen_before 는 B3 것.
- 결과: 아니오 (참고) — JEPA-SCORE 자체는 4/4 오름 (평균 +245.3) 이지만 contrastive reward 는 1/4 오름 (평균 −15.5, 부호 p 0.625).
- 시간: 997 s (wall).
- 경로: `workdir/online/physical_aware/B4/` (before_after.*, before_after_reward.png, jepa_before_shuffle/, gen_after/, videos_after_lora/).

## B5: VJS LoRA 영상 PGML 평가 — VJS-LoRA 로 video 10 개 → PGML 기반 평가

- 설정: B3 방식 LoRA, 학습 prompt 8 × seed 2 = 16 video, 40 step · batch 2 · rank 16 · lr 1e-4. 평가 prompt 10 개 (학습과 겹치지 않음) × seed 1000, base vs vjs_lora.
- 결과 (vjs_lora − base, 10 짝): JEPA-SCORE +145.5 (8/2, p 0.109), LPMC −0.0061 (2/8, p 0.109), PGML −0.0073 (1/9, p 0.021), u_mag −0.65 (1.81→1.16, 1/9, p 0.021), CLIP Temporal +0.0041 (10/0, p 0.002), CLIP text +0.0040 (5/5, p 1.0). 움직임 감소 때문일 가능성 큼. pixel MAE 24–84.
- 뺀 지표: EvalCrafter 전부 (가중치가 vd_pgml 에만), CLIP 은 ViT-L/14 로 대체.
- resume: 평가 생성 중 kill → `[gen] 2 done, 8 to do`.
- 경로: `workdir/online/physical_aware/B5/` (b5_table.*, b5_pairs.csv, eval/{base,vjs_lora}/, videos_base/, videos_vjs_lora/).
- 진행 중: B3b 40 step (vjs_draft) arm 추가, u_mag 보정 비교.

## B6: 근사 VJS 구분 확인 — 근사 VJS (js_gd rSVD) 가 IntPhys 2 타당·위반을 가르는가 (소표본)

- 설정: 18 video (9 짝; B1 online 8 + online_n10 10), T=8, k=3·8·16, p=2 q=1.
- 결과: 아니오. Spearman (근사 대 정확) 0.74 / 0.79 / 0.83. 짝 타당>위반 5/9, 6/9, 5/9 (정확 6/9). video 당 0.85 / 1.5 / 2.7 s (정확 58.7 s), 6.4–6.6 GB.
- resume: `[b6] ks [3, 8, 16]: 2 video 끝남, 16 남음`.
- 경로: `workdir/online/physical_aware/B6/`.

## B6_main: 근사 VJS Main 전체 — IntPhys 2 Main 전체 (1,012 video, 506 짝, 253 scene)

- 방향: 타당 쪽이 아주 약간 높지만 우연과 구별 안 됨. k=8 짝 평균 diff +0.136, 262/506, 부호 p 0.45, AUROC 0.514; k=3 +0.091, 267/506, p 0.23, AUROC 0.520. scene 134/253 (p 0.38). 판정 아니오.
- 종류별: permanence 만 타당 쪽으로 기움 (k=3 71/120 p 0.055); permanence|Medium k=3 34/46 p 0.0016 (보정 전, 탐색적).
- 시간·VRAM: k=3 0.82 s/video 6.4 GB, k=8 1.53 s/video 6.5 GB, 합 약 40 분.
- resume: `6 video 끝남, 1006 남음`, 그 뒤 `602 video 끝남, 410 남음`.
- 경로: `workdir/online/physical_aware/B6_main/` (B6_main_bytype.{csv,json}, B6_main.png, B6_pairs/k={3,8}/).

## 이름 표

| ID | 이름 |
|---|---|
| B1 | 그룹별 VJS 측정 |
| B2 | 그룹별 점수 구분 확인 |
| B3 | VJS 가중 reward LoRA |
| B3b | VJS 미분 LoRA (DRaFT) |
| B4 | contrastive VJS reward LoRA |
| B5 | VJS LoRA 영상 PGML 평가 |
| B6 | 근사 VJS 구분 확인 |
| B6_main | 근사 VJS Main 전체 |
| (주제 A, vd_pgml) A5 | inference time VJS guidance |

## 보기

- 나란히 비교 (8 fps, 차이 ×4 칸): `workdir/online/physical_aware/compare/` (B3_*.mp4, B5_*.mp4, *_grid.png).

## B7: 근사 VJS 타당성 (그룹별 20) — 같은 40 video 에서 정확 VJS 대 근사 VJS (k=3·8·16) 의 경향·그룹 안 순서

- 설정: IntPhys 2 Main condition 층화 10 scene (b1_list --n_scenes 10 --seed 0) = 20 짝 = 40 video (타당 20·위반 20, complete quartet), T=8 fps=4 center, batch 2. 정확 VJS 30 video 새로 잼 (10 은 online_n10 에서 복사), 근사 p=2 q=1 seed 0.
- 미리 정한 판정 (k 마다, 셋 모두): (a) 타당 안 Spearman ≥ 0.8 (b) 짝 방향 일치율 ≥ 80 % (c) 경향 결론 (짝 부호 p<0.05 여부·방향) 이 정확과 같음. 결과: k=3·8·16 모두 아니오 → B7 아니오.
- 경향 (짝 비교 주 분석): 정확 15/20 타당>위반, 평균 짝 diff +26.6, 부호 p 0.041, Wilcoxon p 0.014, scene 8/10 (p 0.11), AUROC 0.52 (scene 평균 뺀 값 0.74). 근사 k=3 9/20 (p 0.82), k=8 11/20 (p 0.82), k=16 12/20 (p 0.50); 방향은 모두 타당 쪽 (평균 diff +0.17 / +0.45 / +0.87) 이지만 유의하지 않음 → (c) 실패.
- 짝 방향 일치율 (근사 대 정확): k=3 0.70 (κ 0.43), k=8 0.70 (κ 0.37), k=16 0.65 (κ 0.22) → (b) 실패.
- 그룹 안 순서 (Spearman 타당 / 위반 / 전체): k=3 0.78 / 0.78 / 0.78, k=8 0.91 / 0.92 / 0.92, k=16 0.92 / 0.94 / 0.93. scene 평균 뺀 잔차 Spearman (전체): 0.46 / 0.58 / 0.61. 순서는 scene 사이 차이 덕에 잘 따라가지만 scene 안 차이는 절반 정도만 재현.
- 시간·VRAM (batch 2): 정확 58.7 s/video, 9.2 GB (batch 1 55.8 s, 5.2 GB); 근사 k=3 0.98 s, k=8 1.68 s, k=16 2.83 s, 6.6–6.7 GB.
- resume: 정확 measure 를 14/40 에서 kill → `[measure] 14 done, 26 to do`.
- 그림: `B7.png` (그룹 상자·산점도), `B7_pairdiff.png` (짝 diff 막대), `eval/B7_hist.png`, `eval/B7_hist_scene_centered.png` (+ `_bins.csv`).
- 경로: `workdir/online/physical_aware/B7/` (B7.json, B7_trend.csv, B7_order.csv, B7_table.json, exact/, B6_approx/, B6_pairs/).
