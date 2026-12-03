"""Physics-IQ best-of-N verifier (2026-12-02): Wan2.2-TI2V-5B I2V 후보 N 개를 verifier 로 골라 공식 Physics-IQ (original) 점수가 오르는지.

scenes                장면-시점 부분집합 (198 → n; 범주·시점 층화, 고정 seed)
gen                   (GPU) 장면 × 후보 k → 5 초 mp4 (조건 = switch frame 한 장)
official_eval         (CPU) 후보 전부의 공식 지표 (Spatial / Spatiotemporal / Weighted spatial IoU, MSE)
physics_iq_best_of_n  (CPU) verifier 별 선택 → 표·CI·Spearman
verifier 점수는 utils_local.physical_aware.detection_metric.score 가 씀 (클수록 위반 → 장면 안 argmin 을 고름).
"""
