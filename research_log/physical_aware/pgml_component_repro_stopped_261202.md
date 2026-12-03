# PGML (baseline) component ablation 재현 (Wan2.1-1.3B LoRA, PhyGenBench) — 사용자 지시로 종료 (2026-12-02)

결론: 논문 트렌드는 재현되지 않음. 미리 정한 검사 7 개 중 2 개만 맞음 (trend_match False). no_lora 와 Table 6 대부분은 미완.
재현 설정: Wan2.1-T2V-1.3B LoRA r16, OpenVid 800 clip × 61 frame (latent 16), 256×448, 1 epoch 800 step, cosine LR 2e-5, λ0 0.1 sched, flow shift 8, seed 하나,
  PhyGenBench 160 prompt × 1 영상 (81 frame, NFE 20), PhyGenEval 오픈 경로 (GPT-4o 없음; 논문은 _average).

| arm | Mech. | Optics | Thermal | Material | Avg | Δ vs no_motion (prompt bootstrap 95% CI) |
|---|---|---|---|---|---|---|
| no_motion | 0.567 | 0.680 | 0.656 | 0.458 | 0.590 | - |
| full | 0.558 | 0.680 | 0.600 | 0.458 | 0.574 | -0.016 [-0.037, 0.005] |
| wo_trans | 0.558 | 0.673 | 0.589 | 0.458 | 0.570 | -0.020 [-0.042, 0.0003] |
| wo_rot | 0.558 | 0.687 | 0.600 | 0.442 | 0.572 | -0.018 [-0.044, 0.007] |
| wo_scale | 0.583 | 0.667 | 0.622 | 0.458 | 0.583 | -0.007 [-0.030, 0.016] |
| ours (LPMC) | 0.567 | 0.687 | 0.622 | 0.475 | 0.588 | -0.002 [-0.027, 0.023] |

- Avg CI 는 모두 0 을 포함. Thermal (30 prompt) 은 wo_trans 만 CI 가 0 아래 [-0.122, -0.011] (다중 비교 보정 없음).
- 학습에서 motion 항이 거의 안 들어감 (train_log 800 step 평균): λ 0.0192, λ·|g_aux|/|g_base| full 0.6% · lpmc 1.0%. 고정 probe motion loss 는 full 0.0708 → 0.0706, lpmc 0.0368 → 0.0351.
  따라서 이 실행은 "motion loss 효과 없음" 의 증거가 아니라 "이 설정에서는 motion 항이 작동하지 않음" 쪽. λ0 = 3 은 돌리지 않음 (미검증).
- EvalCrafter (256×448 영상, 절대값은 논문과 비교 불가): lpmc VQA_A 17.24 VQA_T 25.36 IS 7.19 SD 77.52 Vis 49.29 · wo_rot 17.23 / 26.32 / 7.06 / 77.53 / 49.44. 나머지 arm 없음 → Full 대 no_motion 비교는 없음.

## 남은 것·재개 (지우지 않음: LoRA·영상·latent·평가 중간 기록 모두 그대로)
끝남: LoRA 6 개 (no_motion full wo_trans wo_rot wo_scale lpmc), 영상 160 × 7 arm, PhyGenBench 6 arm, EvalCrafter lpmc·wo_rot. 남음: no_lora PhyGenBench (48/160 에서 이어감), EvalCrafter 5 arm (no_motion·wo_scale 은 일부 영상까지), 최종 표.
  E=../env/conda_envs/home/geonsoo/anaconda3/envs (vd_jepa 기준); export PGB_PY=$E/phygen/bin/python PGB_IV2_PY=$E/phygen_iv2/bin/python (절대 경로로)
  SH=shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh
  GPU=<a> ARMS=no_lora STAGES=eval EVALS=pgb bash $SH
  GPU=<b> ARMS="no_motion full wo_trans wo_scale no_lora" STAGES=eval EVALS=ec bash $SH
  GPU=<a> STAGES=table bash $SH      # 표 (모든 arm 의 phygenbench.json 이 있어야 함)
지금 표: workdir/_analysis/physical_aware/pgml_components_match_paper_table5/clips=800_ep=1_lr=2e-5cos_r=16_T=61_lam=0.1_pg=160_seed=0/eval/partial_261202/pgml_table5.{md,json,csv} (no_lora 없이 6 arm; CPU 로 만듦).
evalcrafter_t6.py 를 고치면 code 지문이 바뀌어 EvalCrafter 값을 다시 잼.

## 알고 있는 문제
- 2026-12-02 에 고침: pgml_repro.py 의 논문 w/o rotation 값을 잘못 옮겨 적었음 (Material 0.571·Avg 0.577 → 논문 0.547·0.571). 판정에는 안 쓰임.
- 프로젝트 규칙과 어긋난 채 돌린 것: code 를 고친 뒤 pytest 를 돌리지 않음; 실행 묶음 script (workdir/online/_launch/pgml_table5_*.sh) 와 shell 의 code_sha 동시 쓰기 수정은 Codex 리뷰를 받지 않음;
  ckpt 에 넣은 evaluator/evalcrafter 를 ckpt_manifest.json 에 적지 않음 (아래 구조 문서에는 2026-12-02 에 적음); shells/README.md 에 pgml_repro·motion_lora shell 이 없음.
- baselines/EvalCrafter/_pylib: scikit-video·timm·open_clip_torch·ftfy 를 pip --target 으로 넣음 (vd env 는 그대로).
- 파일 이름에 table5 가 들어 있음 (2026-12-02 이름 규칙 전에 만든 것).
