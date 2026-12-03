"""주제 B3·B4: JEPA-SCORE 를 reward 로 쓰는 video 생성 모델 LoRA fine-tuning (reward-weighted flow matching).

pipeline (shells/common/physical_aware/B3.sh, B4.sh):
  gen (before, LoRA 없음) → utils_local.jepa_score.measure (score; B4 는 time-shuffle 판도) → reward (prompt 안 가중치)
  → train (Σ w·‖v̂ − v‖², LoRA) → gen (after, 같은 seed, LoRA) → measure → report (before/after 표·그림)
DRaFT 류 직접 미분은 쓰지 않음: JEPA-SCORE = V-JEPA 2 encoder Jacobian 의 log-det 이라 미분하려면 2 차 미분 (4090 에서 video 당 1 분).
모든 단계가 단위 (video, step) 별로 기록하고 같은 명령으로 이어서 돈다.
"""
