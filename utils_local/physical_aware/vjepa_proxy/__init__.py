"""V-JEPA 2 로 만든 물리 proxy 대 VideoPhy PC (2026-11-29 사용자: V-JEPA 활용 proxy 를 만들어 PC 상관이 WMReward 를 이길 때까지 반복).

extract  (GPU) 영상마다 V-JEPA 2 ViT-L encoder·predictor 의 원자료 (token 별 예측 오차 지도 등) 를 record/<db>/vjepa_raw_<ver>/ 에 한 번 저장
plugins  (CPU) 원자료 → 영상별 proxy 점수 (클수록 타당). 새 proxy = plugins.py 에 @proxy 함수 하나
table    (CPU) Spearman ρ (순열 p) 표: 행 ours (Full VJS) · WMReward · 새 proxy, 열 OpenVid (실영상) · 생성형 (VideoPhy)
grid     (CPU) proxy 마다 상·하위 5 % grid mp4 (PC · ours · WMReward · 그 proxy)
"""
