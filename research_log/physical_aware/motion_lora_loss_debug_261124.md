# PGML (baseline) · ours (LPMC) motion loss LoRA — loss 미감소 디버깅 (2026-11-24)

결론: 학습 code 의 gradient·LoRA 갱신은 맞게 돎. "loss 가 안 줄어 보임" 원인 두 가지.
1. 측정: train_log 의 loss 는 step 마다 clip·ε·σ 무작위 → 같은 LoRA 라도 base 0.15–1.1, motion sd 0.055–0.08 로 흔들림 (학습 효과 1–4% 의 4–6 배).
   → `utils_local/lora_train/probe.py` (train.py `--probe_n/--probe_sigmas/--probe_every/--probe_batch/--probe_seed`): 고정 (clip 8 × σ 0.3·0.5·0.7, ε 고정) 에서 base·motion·obj 를 no_grad 로 재서 `<log_dir>/probe_log.csv`, `probe_curve.{png,json}`. 학습·conf 에 영향 없음.
2. 가중치: λ = λ0·(1−σ), λ0 0.1, flow shift 5 라 σ 대부분 0.8–0.95 → 실제 λ 0.01–0.03, motion gradient 몫 ~4%.
   λ=0 대조군과 λ0 0.1 의 probe motion 곡선이 거의 같음 (PGML 0.397→0.399 vs 0.397, LPMC 0.0876 vs 0.0877) → 원래 설정에서 motion 항은 학습에 효과 0. LPMC motion 이 줄어 보인 건 FM 학습 덕.
고친 설정 (shell 기본값은 그대로; 값만 바꿔 실행): LAM0=3 (sched), LR=5e-5, STEPS=80 → 두 method 모두 probe motion·obj 단조 감소
   (PGML motion 0.397→0.368, LPMC 0.107→0.076, FM 0.347→0.289~0.292; λ=0 대조 FM 0.286).
   LR 1e-4 면 감소 폭이 더 큼 (PGML 0.323, LPMC 0.069) 하지만 PGML 0→10, LPMC 30→40 에 작은 반등. λ0 10 은 FM 이 흔들림 (0.29→0.31).
실행: `GPU=3 LAM0=3 LR=5e-5 STEPS=80 PE=10 bash shells/online/exp_add/motion_lora/motion_lora_probe_loss_decreases.sh`
결과: `workdir/_analysis/physical_aware/motion_lora_probe_loss_decreases/{<arm>/<TAG>/{eval,record,results/lora}, eval/probe_summary.png}`
Codex review: `review/codex_r{1,2}_motion_probe_261124.md` (MAJOR 13 건 반영).
주의: λ0 3 은 PGML 논문 값 (0.1) 과 다름 — 본 표 (exp_main _rows) 의 기본값은 바꾸지 않았음.
