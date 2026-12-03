- **MAJOR** — `utils_local/lora_train/cogvideox.py:249`: fp32 VAE를 tiling·checkpointing 없이 미분해, 480×720 첫 frame 묶음의 backward 저장량만 meta 분석상 약 125 GiB입니다. 기본 offline `aprx_vjs_loss`가 H100 80 GB에서도 OOM에 걸립니다. **수정:** decode와 VJP에 동일한 tiling을 적용하고 VAE checkpointing을 지원하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:96`, `:140`, `shells/online/physical_aware/run_B16_smoke.sh:36`: latent를 `datasets/`, LoRA·resume을 `ckpt/`에 기록하여 지정된 출력 경계와 명세의 쓰기 금지를 위반합니다. **수정:** 생성하는 latent·LoRA·resume 경로를 모두 `workdir/` 아래로 옮기세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:178`: 헤더의 판정 규칙은 `우리 arm − videorepa`인데, 실제로는 arm별 원점수 표만 만들고 JSON에 `"표 작성"`을 기록합니다. **수정:** 기준 arm과의 지표 차이를 계산하여 명시된 판정 규칙에 따라 JSON에 저장하세요.
- **MINOR** — `utils_local/lora_train/train.py:310`: `_plot_loss(log)`가 `loss_curve.png/json`을 직접 덮어써 중단 시 파일이 깨질 수 있으며, 마지막 step 저장 후 재시작하면 loop를 건너뛰어 복구하지 않습니다. **수정:** 임시 파일에 작성한 뒤 rename하고, 최종 resume에서도 그래프를 복구하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 1 MINOR)