# Wan2.2-TI2V-5B 추론 설정: online vs offline (2026-11-18, DRY_RUN 의 실제 인자 기준)

`*` = online 과 offline 이 다른 항목.

| 항목 | online (이 4090, 작게) | offline (정석, 공식 model card) |
|---|---|---|
| 해상도 (H×W) * | 256×448 | 704×1280 |
| frame 수 * | 17 | 121 |
| 영상 길이 * | 약 0.7 초 | 약 5.0 초 |
| step (NFE) * | 20 | 50 |
| prompt 수 * | 10 (`prompts_vp10.txt`) | 344 (`videophy.txt`) |
| CPU offload | 켬 | 켬 (폐쇄망 OOM 으로 2026-11-19 변경, 영상 값은 그대로) |
| guidance (CFG) | 5.0 | 5.0 |
| fps | 24 | 24 |
| scheduler | UniPC | UniPC |
| flow shift | 5.0 | 5.0 |
| negative prompt | Wan 기본 문구 | Wan 기본 문구 |
| 정밀도 | transformer bf16, VAE f32 | transformer bf16, VAE f32 |
| seed · prompt 당 영상 | 42 · 1 | 42 · 1 |
| 생성 batch | 2 | 2 |

Run: online `shells/online/exp_main/_all/all_methods_wan22.sh`, offline `shells/offline/exp_main/_all/all_methods_wan22.sh`.
