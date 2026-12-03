"""[phyco] idea1 (2026-11-29): PhyCo (arXiv 2604.28169) 꼴 — VLM 물리 judge (Qwen2.5-VL-3B LoRA, r = ζ_yes − ζ_no)
+ physics-rich data SFT + 미분 가능한 VLM reward 최적화 (DRaFT) on Wan2.2-TI2V-5B. 계획: research_log/phyco/PLAN_261129.md.
  qwen_judge  : judge 불러오기, 미분 가능한 video 전처리 (HF Qwen2VLVideoProcessor 와 같은 patch 순서), reward
  judge_data  : judge 학습·평가 항목 (VideoPhy-2 train human label, PhyCo-Sim, WISA-80K) → jsonl
  judge_train : judge LoRA 학습 (L = −log σ(ζ_correct − ζ_wrong)), resume·batch·--num_gpus
  judge_eval  : held-out acc·AUC·human PC 와 Spearman (+bootstrap CI), resume·batch·--num_gpus
"""
