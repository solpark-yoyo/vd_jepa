# utils_local/third_party/WMReward — 출처

- repo: https://github.com/facebookresearch/WMReward (Inference-time Physics Alignment of Video Generative Models with Latent World Models, CVPR 2026 Highlight, arXiv 2601.10553, Meta FAIR)
- commit: f2af53737f64f12915f249f3ad18012e6afea1ba (2026-06-10), `git clone --depth 1` 로 2026-11-17 에 받음. 파일은 고치지 않음.
- submodule: `vjepa2` 만 pinned commit c2963a47433ecca0ad4f06ec28bcfa8cb5b5cefb 로 `git submodule update --init --depth 1 vjepa2` (code 만, 가중치 아님; MIT, vjepa2/LICENSE).
  `MAGI-1` submodule (생성기·guidance pipeline, 24B) 은 받지 않음.
- license: **CC BY-NC 4.0** (WMReward/LICENSE) — 비상업 연구용 평가 baseline 으로만. vjepa2 는 MIT (+ 일부 Apache).
- README 요약: 사전학습 latent world model (V-JEPA 2) 의 surprise 를 물리 타당성 reward 로 써서 inference time 에 (생성기 재학습 없이) video diffusion 을
  물리적으로 그럴듯한 쪽으로 이끔: Best-of-N (rejection) 과 gradient guidance. PhysicsIQ 에서 MAGI-1 +6.78, Sora 2 +4.13, vLDM +5.68, 최종 62.64%.
  `compute_wmreward.py --video_path …` 가 reward 하나 계산 (기본 ViT-g, torch.hub 로 가중치 자동 내려받음). guidance 는 MAGI-1 fork 의
  `inference.pipeline.pipeline_w_guidance` 안에 있음 (8 GPU torchrun 예시).
- surprise 계산 (utils.py `compute_vjepa_loss_sliding_window`): video [-1,1] → 0–255 → vjepa2 Resize((256,256), bilinear) → ClipToTensor → ImageNet 정규화 →
  16 frame window (stride) 마다 causal mask: 앞 8 frame (4 tubelet) token = context, 뒤 8 frame token = target →
  z = layer_norm(predictor(encoder(context))), h = layer_norm(target_encoder(전체 window))[target] → loss = 1 − cos(z, h) 평균 → window 사이 mean 또는 max.
  target_encoder = deepcopy(encoder) (EMA target 아님). 낮을수록 좋음 (BoN = np.argmin).
- 공식 설정 두 곳: compute_wmreward.py (vitg, window 16, ctx 8, stride argparse 8 / README 2, mode mean, 미리 256² resize) /
  generator_i2v_multinode.py rejection (BoN; vitg, window 16, ctx 8, stride 4, mode max, seed 42, rejection_samples 기본 3).
- 필요한 가중치: 공식 기본 ViT-g `vitg.pt` 16.5 GB (encoder+predictor+target, dl.fbaipublicfiles.com/vjepa2), ViT-H `vith.pt` 10.4 GB, vitg-384, ac-vitg.
  우리가 이미 가진 ViT-L: `ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth` (5 127 726 842 byte = `vitl.pt` 과 같은 크기; key encoder·predictor·target_encoder)
  — predictor 포함. HF `model.safetensors` (VJEPA2Model) 도 predictor 를 포함 (config pred_*), 그러나 공식 code 는 vjepa2 src 형식을 씀 → `original/model.pth` 를 씀.
  WMReward `--model` 선택지에 vitl 은 없음 → 공식 hub 함수 `vjepa2_vit_large` 로 만듦 (B13 의 바꾼 점; ViT-g 는 내려받지 않음, 사용자 확인 필요).
- env vd 에 없는 package: `timm` (vjepa2 가 `drop_path` 하나만 import → wmreward_bon.py 가 timm 이 없을 때만 대체 module), `imageio`
  (diffusers.load_video 용 → 공식 fallback 과 같은 decord loader 사용). flash-attn·flashinfer·MAGI-1 은 guidance/생성용이라 BoN 에 불필요.
- 쓰는 곳: B13: WMReward baseline (BoN) — `utils_local/physical_aware/wmreward_bon.py`, `shells/{online,offline}/physical_aware/run_B13.sh`.
