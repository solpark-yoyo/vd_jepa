# ckpt 폴더 — 오프라인 서버에 손으로 넣을 것 (2026-11-16)

이 폴더의 code·shell 은 `ckpt/` 를 ROOT 기준 상대 경로로만 읽는다 (`ckpt/original_ckpt/<model>`; 바꿀 때는 CKPT_ROOT·MODEL_KEY 등 환경변수).
아래 표의 폴더를 같은 자리에 복사한 뒤 `bash shells/others/check/ckpt_check.sh` (TODO=<id> 로 그 TODO 만, SHA=1 이면 sha256 도) 로 확인한다.
기계용 목록 (파일마다 경로·크기, 100 MB 이상은 sha256): `utils_local/check/ckpt_manifest.json` (만들기 `python -m utils_local.check.ckpt_manifest make`, 쓰는 TODO·출처는 `utils_local/check/ckpt_needs.json`).
복사는 `rsync -a` (hf_hub 의 snapshots → blobs 상대 symlink 를 그대로). `.cache/huggingface/` 와 `*.lock` 은 HF 다운로드 기록이라 없어도 된다.

## 1. 넣을 폴더

| ckpt/ 아래 자리 | 크기 | 파일 수 | 출처 (HF repo · revision) | 쓰는 TODO · shell |
|---|---:|---:|---|---|
| `original_ckpt/baselines/videorepa/teacher/VideoMAEv2` | 0.16 GiB (173,574,417 B) | 1 | HF OpenGVLab/VideoMAE2 distill/vit_b_k710_dl_from_giant.pth (Apache-2.0) | B9 |
| `original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32` | 0.57 GiB (608,863,580 B) | 8 | EvalCrafter 공식 CLIP (= HF openai/clip-vit-base-patch32; EvalCrafter `checkpoints/clip-vit-base-patch32`). 4090: vd_pgml `ckpt/original_ckpt/EvalCrafter-extra/clip-vit-base-patch32` 에서 `.cache` 빼고 복사 (2026-11-17), bin = EvalCrafter-Models `clip_vit_base_patch32_pytorch_model.bin` 과 sha256 같음 | B5, B9 (PGML 식 CLIP Temporal·text, `b5_metrics`) |
| `original_ckpt/evaluator/phyeval/videocon_physics` | 26.65 GiB (.bin 13.32 + safetensors 13.33; 코드는 safetensors 를 읽음) | 13 | HF videophysics/videocon_physics (VideoPhy, ICLR 2025 평가기 VideoCon-Physics; MIT) @ `2b908dfc0443` | B8, B9 |
| `original_ckpt/evaluator/phyeval/videophy_2_auto` | 26.65 GiB (.bin 13.32 + safetensors 13.33; 코드는 safetensors 를 읽음) | 15 | HF videophysics/videophy_2_auto (VideoPhy-2, ICLR 2026 AutoRater; MIT) @ `ca38370e1dcc` | B8, B9 |
| `original_ckpt/ours/CogVideoX-5b` | 20.05 GiB (21,528,708,730 B) | 20 | HF zai-org/CogVideoX-5b @ `8fc5b281006c` (VideoREPA 논문 바탕 모델; 2026-11-17 owner 허락) | B15 |
| `original_ckpt/baselines/videorepa/released/VideoREPA_5B` | 0.25 GiB (264,286,184 B) | 1 | HF aHapBean/VideoREPA @ `5438a0208c97` 의 VideoREPA_5B/pytorch_lora_weights.safetensors (작가 공개 LoRA, rank 128; 2026-11-17 owner 허락) | B15 |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers` | 31.85 GiB (34,203,021,834 B) | 29 | HF Wan-AI/Wan2.2-TI2V-5B-Diffusers (4090: vd_pgml/ori_vd_pgml_0/ckpt/original_ckpt/Wan2.2-TI2V-5B-Diffusers 를 복사, 2026-11-16) @ `b8fff7315c76` | B3, B3b, B3c, B4, B5, B9 |
| `original_ckpt/vjepa2-vitl-fpc64-256` | 5.99 GiB (6,432,230,600 B) | 8 | HF facebook/vjepa2-vitl-fpc64-256 (사본: HF ParkSol/ori_vd_jepa 의 ckpt/original_ckpt/vjepa2-vitl-fpc64-256) @ `b3c1679b7c34` | B1, B2, M0, M1, M2, M3, jepa_openvid/01_measure, jepa_openvid/02_topk, imagenet64/01_measure |
| `original_ckpt/baselines/physvid/released` | 34.99 GiB (37,565,737,030 B) | 26 | HF 5aurabhpathak/physvid @ 4a48e99d80f8 의 physvid.pt (PhysVid CVPR 2026 공식 모델, 21,470,896,352 B) + HF DAMO-NLP-SG/VideoLLaMA3-7B @ d5b763e36886 (PhysVid 추론용 VLM, 사용자 승인 다운로드 2026-11-18). revision·sha256 은 각 SOURCE.json @ `4a48e99d80f8` | physical_aware_eval/physvid, B14 |
| `original_ckpt/evaluator/phyeval/phygenbench/clip-vit-large-patch14` | 1.60 GiB (1,714,256,474 B) | 8 | HF openai/clip-vit-large-patch14 @ 32bd64288804d66eefd0ccbe215aa642df71cc41 (이 서버 ~/.cache/huggingface/hub 사본을 복사, 다시 받지 않음) | - |
| `original_ckpt/evaluator/phyeval/phygenbench/hf_hub` | 52.91 GiB (56,814,540,842 B) | 88 | HF cache 구조 (vd_pgml 에서 옮김, 사용자 지시 2026-11-18): openai/clip-vit-large-patch14, openai/clip-vit-large-patch14-336, zhiqiulin/clip-flant5-xxl, google/flan-t5-xxl (config·tokenizer 만), lmms-lab/llava-next-interleave-qwen-7b-dpo, google/siglip-so400m-patch14-384, OpenGVLab/InternVideo2-Stage2_1B-224p-f4, bert-large-uncased | physical_aware_eval/phygenbench |

주요 가중치 (표에는 일부만; 전부는 ckpt_manifest.json 의 sha256, PhyGenBench hf_hub 의 blob 은 파일 이름이 곧 sha256) sha256 (hf_etag = HF 가 준 LFS sha256, computed = 이 서버에서 계산):

| 파일 (ckpt/ 아래) | 크기 | sha256 | 근거 |
|---|---:|---|---|
| `original_ckpt/vjepa2-vitl-fpc64-256/model.safetensors` | 1,303,947,864 | `25466aef85727d16546c6cf8c99f12fcfad9cbca8225d45f23685e2e025b786b` | hf_etag |
| `original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth` | 5,127,726,842 | `5346856ec9df69487fe72a25bf2632aaa8112df33fb67708e3f7374edc1f7012` | hf_etag |
| `original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32/pytorch_model.bin` | 605,247,071 | `a63082132ba4f97a80bea76823f544493bffa8082296d62d71581a4feff1576f` | computed (vd_pgml 원본과 같음) |
| `original_ckpt/evaluator/phyeval/videocon_physics/pytorch_model.bin` | 14,305,657,064 | `bdb3adb98355f6824198aa853d175827988a755ce703dc62fe2f61ce190c63ce` | hf_etag |
| `original_ckpt/evaluator/phyeval/videophy_2_auto/pytorch_model-00001-of-00002.bin` | 9,995,752,315 | `466479884912c43c11d06f85fc9cdca9ad5080cb18297fd11fb3fef753037138` | hf_etag |
| `original_ckpt/evaluator/phyeval/videophy_2_auto/pytorch_model-00002-of-00002.bin` | 4,309,856,976 | `e08ad83c91e5d7978988ab6263c0b294ad04ba2baa564340a3eaede10a11127a` | hf_etag |
| `original_ckpt/evaluator/phyeval/videocon_physics/model-00001-of-00003.safetensors` | 5,362,738,888 | `d7d27d49916ae584499d4ca7f09c41212a81099198b144b9576a8a8276cc82e5` | computed (bin 에서 변환) |
| `original_ckpt/evaluator/phyeval/videocon_physics/model-00002-of-00003.safetensors` | 5,352,163,800 | `c97f2c9b3b85e72ba4c5bc370b84a5264dac985e8e407a4f097d3f95b49e3c48` | computed (bin 에서 변환) |
| `original_ckpt/evaluator/phyeval/videocon_physics/model-00003-of-00003.safetensors` | 3,590,492,048 | `ce7e1be831287dba68a2eeab1c15929c5853515177e06e58e6b4a5e45be40172` | computed (bin 에서 변환) |
| `original_ckpt/evaluator/phyeval/videophy_2_auto/model-00001-of-00003.safetensors` | 5,362,738,888 | `ffa6a81c0cdb0da29c81feffcaa4d9ed5f21c1f3319db6c19f2f7ffe0b252930` | computed (bin 에서 변환) |
| `original_ckpt/evaluator/phyeval/videophy_2_auto/model-00002-of-00003.safetensors` | 5,352,163,800 | `835759aa5f31666f683b98581e2f01a3ec88d223e124e77ed986d49edffb1b01` | computed (bin 에서 변환) |
| `original_ckpt/evaluator/phyeval/videophy_2_auto/model-00003-of-00003.safetensors` | 3,590,492,048 | `b912673efffd967a6bb03cd400c10c7f42e5d1d5ee98fc2de8e1886164360e08` | computed (bin 에서 변환) |
| `original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth` | 173,574,417 | `8141a6955e0700d11bf15928fe6d61e5cfe482606fed8cfdddb1b922c0fd88ec` | computed |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/text_encoder/model-00001-of-00003.safetensors` | 4,935,812,536 | `a8e861969c7433e707cc5a74065d795d36cca07ec96eb6763eb4083df7248f58` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/text_encoder/model-00002-of-00003.safetensors` | 4,983,103,192 | `d57d948ece4837d850b7a859a4415121d57cacf8b9ee1d4db200c67f592902d7` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/text_encoder/model-00003-of-00003.safetensors` | 1,442,935,480 | `0da9ee284e21d1406df708788db1d502d95d75f69faa25cd26151bf8829b7c5f` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/transformer/diffusion_pytorch_model-00001-of-00005.safetensors` | 4,978,254,344 | `511bec832a201caa410d09c5ce7dbbf8ad2708c345d82038f684fc74cce982be` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/transformer/diffusion_pytorch_model-00002-of-00005.safetensors` | 4,846,784,976 | `7c42724912b1911429125dc50c0e9a49ccbada5a601b657d4ed2e15e7597c193` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/transformer/diffusion_pytorch_model-00003-of-00005.safetensors` | 4,972,658,392 | `e9c3d0c76de786566382f8258101fea973ae37681c6e9fe0e5fe1fb93b806424` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/transformer/diffusion_pytorch_model-00004-of-00005.safetensors` | 4,846,785,080 | `a331121771790939678db6f585553fd5184609f7d02593c699a4d241b0d834c5` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/transformer/diffusion_pytorch_model-00005-of-00005.safetensors` | 354,751,840 | `78b655685c47efdb2349f36826bb101264e9f212a16325d584aeb5f53c88e719` | hf_etag |
| `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/vae/diffusion_pytorch_model.safetensors` | 2,818,777,808 | `62cd18f19438e35b32ac63020e2852f566e9b02f46b6cdbd87972a356e3c6f4b` | hf_etag |
| `original_ckpt/baselines/physvid/released/physvid.pt` | 21,470,896,352 | `b18a5f4b907f858f4642cd0c1d974f5142e7170d51a0bbd1077d68f62182d2c3` | hf_etag |
| `original_ckpt/baselines/physvid/released/VideoLLaMA3-7B/model-00001-of-00004.safetensors` | 4,877,660,776 | `cf34749d69dab7940984ef88be8a33e161e467809c0aacf8825ac7de0a841cf6` | computed |
| `original_ckpt/baselines/physvid/released/VideoLLaMA3-7B/model-00002-of-00004.safetensors` | 4,932,751,008 | `0ff2ad8aea2d46c9a2f215a781975144a09de6c1d9a8225d71da130913c34f4a` | computed |
| `original_ckpt/baselines/physvid/released/VideoLLaMA3-7B/model-00003-of-00004.safetensors` | 4,992,883,728 | `bd3e1c5410fb5b59e26fab11ea36d594a8ff0e11ff9fa56853c8f50a9ec3f61f` | computed |
| `original_ckpt/baselines/physvid/released/VideoLLaMA3-7B/model-00004-of-00004.safetensors` | 1,286,291,720 | `47e9f7d43163f99f20820ae8f6a95c8440cc66d195b75aa6a662372cacfc9bfb` | computed |

`original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers` 는 우리 바탕 모델이다. 4090 에서는 vd_pgml 의 사본을 복사해 넣었다 (2026-11-16; vd_pgml 쪽은 주제 A 가 쓰므로 그대로). H100 에서도 같은 자리에 넣는다.


### ckpt 경로 구조 (규칙)
```
ckpt/original_ckpt/ours/<model>/                  우리 바탕 모델 (ours/Wan2.2-TI2V-5B-Diffusers)
ckpt/original_ckpt/<model>/                       proxy 모델 (vjepa2-vitl-fpc64-256; ours/ 로 옮길지는 B7 뒤 결정)
ckpt/original_ckpt/evaluator/<bench>/<model>/     평가기 (evaluator/phyeval/{videocon_physics, videophy_2_auto} = VideoPhy·VideoPhy-2)
ckpt/original_ckpt/evaluator/phyeval/{videorepa,pgml,phygenbench}/<model>/   평가 프로토콜별 평가기 (pgml/clip-vit-base-patch32 = PGML·EvalCrafter CLIP; phygenbench/{clip-vit-large-patch14, hf_hub} = PhyGenBench 평가 모델 8 종; VideoREPA 평가기 (videocon_physics·videophy_2_auto) 의 videorepa/ 로 옮김은 예정, 아직 안 옮김)
ckpt/original_ckpt/baselines/<방법>/teacher|released/   baseline 방법에만 쓰는 가중치 (original_ckpt/baselines/videorepa/teacher/VideoMAEv2 = VideoREPA teacher; 공개 가중치는 released/; baselines/physvid/released/{physvid.pt, VideoLLaMA3-7B} = PhysVid)
ckpt/lora_ckpt/ours/<바탕>/<loss>/<ID>/<hp>/seed=S/      우리가 학습한 LoRA·resume.pt·loss_curve (loss = base, aprx_vjs_loss, vjs_rw, vjs_draft …)
ckpt/lora_ckpt/baselines/<방법>/<바탕>/<ID>/<hp>/seed=S/  baseline 방법을 우리가 다시 학습한 것 (예 baselines/videorepa/Wan2.2-TI2V-5B-Diffusers/B9/…, baselines/phantom/…)
```
우리 것은 `ours/`, baseline 방법은 `baselines/<방법>/` (소문자 한 단어) 으로 감싸 폴더 이름만 보고 구분한다 (사용자 지정 2026-11-16). 같은 규칙이 `~/.claude/CLAUDE.md` 전역 규칙 5 와 ROOT `CLAUDE.md` 에 있다.

## 2. 읽지 않는 것 (optional, 빼고 복사해도 ckpt_check 가 통과)

- `original_ckpt/vjepa2-vitl-fpc64-256`: ['original/', 'notebook', 'README.md', '.gitattributes'] — 코드가 읽는 것: model.safetensors, config.json, video_preprocessor_config.json. optional 은 읽지 않음 (빼고 복사해도 됨; original/model.pth = 원 PyTorch ckpt 5.1 GB). B2 는 B1 의 sv/ 만 읽지만 B1 이 가중치를 씀

- `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers`: ['assets/', 'examples/', 'README.md', '.gitattributes'] — 코드가 읽는 것: model_index.json, scheduler/, text_encoder/, tokenizer/, transformer/, vae/ (diffusers WanPipeline). 필요 20 파일 (전체 29).

## 갱신 기록

- 2026-11-16: 처음 씀 (폴더 재정리). 이 4090 에서는 ckpt 가 vd/ori_vd_0/ckpt 와 하드링크 (추가 용량 없음) 이지만 code 는 그것을 전제로 하지 않는다.
- 2026-11-16: `original_ckpt/Wan2.2-TI2V-5B-Diffusers` (31.85 GiB, 29 파일, sha256 = HF etag) 를 B3·B4 (JEPA reward LoRA) 용 "H100 에 손으로 넣을 목록" 으로 추가. 목록은 vd_pgml 사본에서 `python -m utils_local.check.ckpt_manifest add --top original_ckpt/Wan2.2-TI2V-5B-Diffusers --src <사본>` 로 만듦, 4090 의 vd_jepa 에는 복사·링크하지 않음.
- 2026-11-16: B8: VD 물리 타당성 평가기 가중치 `original_ckpt/evaluator/phyeval/videocon_physics` (13.32 GiB, VideoPhy) · `videophy_2_auto` (13.32 GiB, VideoPhy-2) 와 B9 teacher `original_ckpt/VideoMAEv2/vit_b_k710_dl_from_giant.pth` (173.6 MB, sha256 8141a695…) 를 받아 넣음 (사용자 허락). sha256 = HF etag. ckpt 경로 구조 규칙 절 추가.
- 2026-11-16: VideoMAEv2 teacher 를 `original_ckpt/VideoMAEv2` → `original_ckpt/baselines/videorepa/teacher/VideoMAEv2` 로 옮김 (같은 디스크 mv, sha256 같음; 사용자: baseline 가중치는 ckpt/baselines/<방법>/).
- 2026-11-16: baselines 를 `ckpt/baselines/` → `ckpt/original_ckpt/baselines/` 로 옮김 (사용자: baselines 도 original_ckpt 안에). sha256 그대로.
- 2026-11-16: Wan2.2-TI2V-5B-Diffusers 를 vd_pgml 에서 복사해 `original_ckpt/ours/` 에 넣음 (29 파일, 34,203,098,868 B, 목록·크기 일치; H100 전용 표시 지움). LoRA 저장 규칙 `ckpt/lora_ckpt/{ours,baselines}/…` 추가.
- 2026-11-16: ckpt 경로 규칙을 하네스에 넣음 (전역 CLAUDE.md 규칙 5, ROOT CLAUDE.md, PROXY_PIPELINE). baseline 은 `baselines/<방법>/` 으로 감쌈 (사용자 지정).
- 2026-11-16: B9 (LoRA loss 비교) 가 학습 LoRA 를 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{base,aprx_vjs_loss}/B9/<hp>/seed=S/` 와 VideoREPA 재학습 `lora_ckpt/baselines/videorepa/Wan2.2-TI2V-5B-Diffusers/B9/<hp>/seed=S/` 에 씀 (lora.safetensors·resume.pt·train_log.csv·conf.json·loss_curve·repa 는 extra.pt = projector). 학습 산출물이라 manifest 에는 넣지 않음. repa teacher feature cache 는 `datasets/physical_aware/aux_latents/<…>/repa_teacher/`.
- 2026-11-17: 평가기 `evaluator/phyeval/{videocon_physics, videophy_2_auto}` 의 pytorch_model*.bin 을 safetensors 3 shard + model.safetensors.index.json 으로 한 번 변환 (사용자 결정; transformers 4.57 은 torch<2.6 에서 .bin 을 거부, 보안 검사는 끄지 않음). .bin 은 그대로 둠. tensor 949 개 전부 이름·shape·dtype·값 대조 같음, sha256 은 각 폴더 safetensors_convert.json. 각 top 26.65 GiB (+13.3 GiB). script `utils_local/check/bin_to_safetensors.py`.
- 2026-11-17: B9 online 옛 형식 LoRA 3 개 (base, aprx_vjs_loss, baselines/videorepa) 를 같은 자리 `seed=0_old_r1` 로 옮김 (Codex r1 수정 전 학습, resume conf 형식 바뀜; 지우지 않음, 파일 수·크기 대조 OK; 기록 research_log/physical_aware/B9_lora_moved_old_r1.txt).
- 2026-11-17: (Codex r2) B9 LoRA `<hp>` 끝에 `_t<8자>` 를 붙임 = 그 loss 의 학습 설정·입력 전부 (H·W·T·clip 수·steps·batch·rank·lr, 학습 clip csv sha256, Wan·latent 경로, loss 별 λ·k·p·q·sign·jepa 창·V-JEPA 경로·code 판 / REPA teacher·경로·layer·ds·coef·margin·RoPE 판 / rw 가중치 sha256) 의 sha256 (`shells/others/physical_aware/lora_loss_arms_body.sh` train_txt; 이번 실행 값은 `<cond>/record/<arm>/train_settings.txt`). 경로 규칙 `lora_ckpt/ours/<바탕>/<loss>/B9/<hp>/seed=S` 는 그대로. 기존 `seed=0_old_r1` 폴더는 건드리지 않음 (새 이름이라 다음 실행은 새 폴더에서 학습).
- 2026-11-17: PGML 식 평가 (B5·B9 의 `b5_metrics` CLIP Temporal·text) 를 PGML 처럼 EvalCrafter 공식 CLIP ViT-B/32 로 (사용자 결정). vd_pgml `EvalCrafter-extra/clip-vit-base-patch32` 의 8 파일 (.cache 제외) 을 `original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32` 로 `cp --preserve` 복사 (원본 그대로), 8 파일 sha256 원본과 같음; pytorch_model.bin (605,247,071 B, a6308213…) 은 EvalCrafter-Models 의 clip_vit_base_patch32_pytorch_model.bin 과도 같음. ViT-B-32.pt (OpenAI clip 패키지 형식) 는 공식 Scores_with_CLIP.py 가 안 읽어 안 넣음, RAFT 는 b5 지표 (LPMC·PGML translation = FFT/위상 기반) 가 안 써 안 넣음. 경로 규칙 `evaluator/phyeval/{videorepa,pgml}/<model>` 추가 (VideoREPA 평가기의 videorepa/ 이동은 예정). manifest `add`.
- 2026-11-17: B9 전 loss 비교 (B2c) 로 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{vjs_rw,vjs_rw_contrastive,vjs_draft}/B9/<hp>/seed=S/` 추가 (같은 파일 꼴). vjs_rw* 의 `<hp>` = …_b<β>_s<sign>_g<group>_jT<T>s<stride>_t<8> (가중치 csv sha256 포함). 학습 산출물이라 manifest 에는 넣지 않음.
- 2026-11-17: B15 (VideoREPA 바탕 모델 공식 재현) 용으로 받음 (owner 허락): `original_ckpt/ours/CogVideoX-5b` (HF zai-org/CogVideoX-5b @ 8fc5b281006c, 20 파일 + .gitattributes, 21,528,708,730 B) 와 `original_ckpt/baselines/videorepa/released/VideoREPA_5B/pytorch_lora_weights.safetensors` (HF aHapBean/VideoREPA @ 5438a0208c97, 264,286,184 B; 이 폴더는 이 파일 하나뿐, config 없음). huggingface_hub snapshot_download (allow_patterns), 파일마다 크기 = HF API 크기 확인. 평가기 needed_by 에 B15 추가. manifest `make`.
- 2026-11-17: B16 (CogVideoX-5B backend, `lora_train.train --backbone cogvideox`) 이 LoRA 를 `lora_ckpt/ours/CogVideoX-5b/<loss>/<ID>/<hp>/seed=S/` (offline 본 실험 `cogvideox_vjs_loss_beats_videorepa.sh` 는 VideoREPA 재학습을 `lora_ckpt/baselines/videorepa/CogVideoX-5b/B16/<hp>/seed=S/`) 에 씀. 파일 꼴: `pytorch_lora_weights.safetensors` (diffusers CogVideoX peft 형식, key `transformer.transformer_blocks.N.attn1.{to_q,to_k,to_v,to_out.0}.lora_{A,B}.weight` = 공개 VideoREPA_5B 와 같은 loader, scale = lora_alpha/r) + `.json` (rank·lora_alpha·conf) · resume.pt · conf.json. 4090 smoke 로 `ours/CogVideoX-5b/base/B16_smoke/{r128_a64_…_steps2_…_tafa1b5cb/seed=0, r128_a64_…_steps6_…_ta184a084/seed=1}/` (각 505 MB) 추가. 학습 산출물이라 manifest 에는 넣지 않음.
- 2026-11-17: (owner: online CogVideoX 는 낮춘 해상도) smoke 기본을 288×432×25 로 바꿔 `ours/CogVideoX-5b/base/B16_smoke/r128_a64_lr1e-4_bs1_steps2_clips2_288x432x25_tefc33ee/seed=0/` (505 MB) 추가. 위 240×352×9 smoke LoRA 2 개는 그대로 둠 (workdir 쪽 기록은 B16_smoke/240x352x9/ 로 옮김).
- 2026-11-17: CogVideoX optimizer 를 공식 VideoREPA 설정으로 바꾼 뒤 smoke (3 step, warmup 2) LoRA `lora_ckpt/ours/CogVideoX-5b/base/B16_smoke/r128_a64_lr1e-4_bs1_steps3_clips2_288x432x25_t90192359/seed=0/` (505 MB) 추가 (conf "optim" 이 들어가 옛 smoke LoRA 와 resume 조건이 다름). 학습 산출물이라 manifest 에는 넣지 않음.
- 2026-11-18: B18 (`shells/online/exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh`, `utils_local/physical_aware/b18_train.py`) 가 InfoNCE LoRA 를 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{vjs_infonce,vjs_infonce_temporal}/B18/r16_lr1e-4_steps40_clips8_256x448x17_B4n1K1_q0.1_tau0.1_lamgradnorm0.1_t<8>/seed=0/` 에 씀 (lora.safetensors(.json)·resume.pt·conf.json·clean_feats.pt = 학습 clip 8 개의 V-JEPA 2 clean feature). 학습 산출물이라 manifest 에는 넣지 않음.
- 2026-11-18: `original_ckpt/evaluator/phygenbench/clip-vit-large-patch14` (8 파일, 1,714,256,474 B; HF openai/clip-vit-large-patch14 @ 32bd6428) 를 이 서버 `~/.cache/huggingface/hub` snapshot 에서 복사 (사용자: 서버에 있는 가중치는 다시 받지 않음; cache 는 건드리지 않음). PhyGenBench 공식 code 의 frame 검색 CLIP. 대조: model.safetensors sha256 = HF LFS oid a2bf730a…, 나머지 7 파일 git blob sha1 = HF blob 이름, 모두 일치. `ckpt_needs.json`·`ckpt_manifest.json` 갱신.

- 2026-11-18 (사용자 지시): PhyGenBench 평가 모델 8 종 (bert-large-uncased, flan-t5-xxl, siglip-so400m-patch14-384, llava-next-interleave-qwen-7b-dpo, clip-vit-large-patch14, clip-vit-large-patch14-336, InternVideo2-Stage2_1B-224p-f4, clip-flant5-xxl; 53 GB) 를 `vd_pgml/ori_vd_pgml_0/ckpt/original_ckpt/hf_hub/` 에서 `ckpt/original_ckpt/evaluator/phygenbench/hf_hub/` 로 옮김 (다운로드 없음). 옛 자리에는 주제 A 가 계속 돌도록 새 자리를 가리키는 symlink 를 남김. 기록: research_log/physical_aware/move_hf_hub_261118.tsv.
- 2026-11-18: `original_ckpt/evaluator/phygenbench/hf_hub/` (HF cache 구조, 8 모델; vd_pgml 에서 옮김, 사용자 지시) 를 PhyGenBench 평가 가중치 자리로 정함. 위에서 복사한 `phygenbench/clip-vit-large-patch14` 는 같은 snapshot 의 중복이라 code 가 읽지 않음 (지우지 않고 사용자 결정 대기).

- 2026-11-18 (사용자 승인 다운로드): `original_ckpt/baselines/physvid/released/physvid.pt` (HF 5aurabhpathak/physvid, PhysVid CVPR 2026 공식 모델), `original_ckpt/ours/Wan2.1-T2V-1.3B/` (HF Wan-AI/Wan2.1-T2V-1.3B). revision·sha256 은 각 폴더 SOURCE.json.
- 2026-11-18 (사용자 지시, 자리 이동): PhyGenBench 평가 가중치 `original_ckpt/evaluator/phygenbench/` (clip-vit-large-patch14, hf_hub) 를 `original_ckpt/evaluator/phyeval/phygenbench/` 로 옮김 (같은 디스크 mv, 가중치 안 건드림; 평가 프로토콜별 `evaluator/phyeval/<프로토콜>/` 묶음에 맞춤). 위 기록의 옛 경로 `evaluator/phygenbench/…` 는 모두 이 새 자리로 읽을 것. 기록: research_log/physical_aware/move_phygenbench_phyeval_261118.tsv. `ckpt_needs.json`·`ckpt_manifest.json` 의 키·경로 갱신 (크기·sha256 그대로).
- 2026-11-18 (사용자 승인 다운로드): `original_ckpt/baselines/physvid/released/VideoLLaMA3-7B/` (HF DAMO-NLP-SG/VideoLLaMA3-7B @ d5b763e36886, 23 파일; PhysVid 추론용 VLM; SOURCE.json). 같은 `released/` 의 physvid.pt 와 함께 manifest 에 `original_ckpt/baselines/physvid/released` 한 자리로 넣음 (`ckpt_manifest add`).
- 2026-11-18: 변환본 `original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers/` (`shells/others/check/convert_wan21_diffusers.sh`, 원본 `ours/Wan2.1-T2V-1.3B` 에서 CPU 변환; 텍스트 인코더는 Wan2.2-TI2V-5B-Diffusers 것을 씀). 이 문서를 고칠 때까지 변환이 안 끝나 (model_index.json·SOURCE.json 없음) manifest 에 넣지 않음. 사용자 지정: Wan2.1-T2V-1.3B (원본)·변환본은 PC·폐쇄망으로 전송하지 않음 (폐쇄망에 이미 있고 거기서 변환 script 를 돌림) 이라 변환이 끝나도 manifest·위 "넣을 폴더" 표에는 넣지 않는다 (ckpt_check 가 폐쇄망에서 BAD 로 보지 않게). 원본 `ours/Wan2.1-T2V-1.3B` 도 같은 이유로 manifest 에 없음.
- 2026-11-18: `original_ckpt/ours/Wan2.1-T2V-1.3B-Diffusers/` 변환 완료 (17 GB, flow shift 8.0, transformer 1419.0 M parameter; 입력 지문 = 부품별 `.part.json`, 출처 = `SOURCE.json`). 전송·manifest 대상 아님 (폐쇄망에서 `shells/others/check/convert_wan21_diffusers.sh` 로 만듦).
- 2026-11-19: (자리 규칙만, ckpt 안 파일은 그대로) B14 의 baseline 방법 LoRA 를 offline 에서는 `lora_ckpt/baselines/{pgml,pgmltrans}/<바탕>/B14/<hp>/seed=S/` 에 씀 (`shells/others/physical_aware/motion_loss_lora_body.sh` lora_root_of; Wan2.1·CogVideoX 는 원래부터 이 자리). online Wan2.2 의 pgml_loss·pgml_trans_loss 는 끝난 LoRA 가 있는 옛 자리 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{pgml_loss,pgml_trans_loss}/B14/` 그대로. 새 자리에 LoRA·resume.pt 가 없고 옛 자리 `ours/<바탕>/<loss>/B14/<같은 hp>/seed=S` 에 있으면 옛 자리를 씀 (다시 학습하지 않음). 학습 latent 캐시 새 자리는 method 마다 `workdir/<mode>/<exp>/<바탕>/_data/physical_aware/latents/<prefix>_<H>x<W>_T=<T>_<method>/` (auto 규모는 scale_prepare 의 공용 캐시를 읽기만). online Wan2.2 는 data 경로가 바뀌어 hp hash 가 달라지므로 끝난 LoRA 를 그대로 다시 쓰지 않음 (다시 쓰려면 WAN_DATA_DIR=<옛 datasets 캐시>). ckpt_manifest 는 바뀌지 않음.
- 2026-11-20: (정리 조사에서 찾은 빠진 기록, ckpt 안 파일은 그대로) 이미 있던 학습 LoRA 두 자리를 적음.
  `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/ours_trans_loss/B14/<hp>/seed=0/` (B14 motion loss LoRA 의 우리 translation loss arm; hp 3 개 `r16_bs1_steps40_clips8_256x448x17_{lr1e-4_lamsched0.1_t6efbfd30, lr1e-4_lamsched0.1_tdd60ce5a, lr5e-5_lamsched0.01_t8b52f5d7}`, 파일 12, 1,158,139,307 B, 2026-11-17),
  `lora_ckpt/ours/CogVideoX-5b/vjs_rw/B16/r128_a64_lr1e-4_bs1_steps40_wu4_clips8_384x576x25_t2d5732d3/seed=0/` (B16 online CogVideoX-5B vjs_rw arm, 파일 4, 2,114,393,945 B, 2026-11-18). ckpt 파일을 더하거나 옮기지 않았으므로 `ckpt_manifest.json` 은 다시 만들지 않음 (manifest 는 그 "made" 시점 snapshot 이라 이후 학습 LoRA 는 들어 있지 않음; 다시 만들려면 GPU·disk 가 한가할 때 `python -m utils_local.check.ckpt_manifest make`).
- 2026-11-25: VJS triplet 선호 학습 (shells/{online,offline}/exp_main/phy_aware/vjs/ours/vjs_triplet_*.sh) 이 학습 LoRA 를 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{vjs_triplet_dpo,vjs_triplet_dpo_random}/vjs_triplet_pref/r<rank>_lr<lr>_bs<batch>_steps<n>_beta<β>_<DB 이름>/seed=S/` 에 씀 (b12_train 출력: lora.safetensors·resume.pt·train_log.csv·conf.json·loss_curve). GRPO (준비만, 실행 전) 자리 `lora_ckpt/ours/<바탕>/vjs_triplet_grpo/vjs_triplet_pref/r…_G…_nfe…_kl…_clip…_ep…_<DB 이름>/seed=S/`. 학습 산출물이라 manifest 에는 넣지 않음. 짝 latent cache 는 `workdir/<mode>/exp_main/<바탕>/_data/physical_aware/vjs_triplets/<DB 이름>/record/cache_{vjs,random}/`.
- 2026-11-29: PhyProbe 원본 evaluator (Ku et al., NeurIPS 2026, MIT; V-JEPA proxy 대 PC 표의 비교 행) 가중치를 `original_ckpt/evaluator/phyprobe/` 에 직접 둠 (사용자 지시: ckpt 는 폴더에 직접).
  `pecore_paper.pt` (head, 4,068,561 B, sha256 09f167da…; HF vinesmsuic/PhyProbe 와 같은 크기), `PE-Core-G14-448.pt` (frozen backbone, 9,677,371,030 B; HF facebook/PE-Core-G14-448).
  읽는 code: `utils_local/physical_aware/vjepa_proxy/phyprobe_score.py` (env phyprobe = python 3.11). manifest 는 다운로드가 끝난 뒤 다시 만듦.
- 2026-11-29: `original_ckpt/clip-vit-large-patch14/` (HF openai/clip-vit-large-patch14 의 config·tokenizer·model.safetensors 사본) — VL-JEPA 식 proxy (plugins.vljepa_text) 의 text embedding. 이 서버 ~/.cache/huggingface 에서 복사.
- 2026-11-29 (사용자 승인 다운로드, MOTIVE 재구현 — research_log/motive_261129/): 
  `original_ckpt/flow/alltracker/alltracker.pth` (66,005,722 B, sha256 ffd9ebcfb6d206d5… = HF etag; HF aharley/alltracker @ c8ba3122; 논문의 flow 모델 AllTracker; code `baselines/alltracker` @ e7553135, MIT) — 읽는 code `utils_local/motive/flow.py` (`Net(16, init_weights=False)`: 기본값 True 는 torchvision convnext_tiny 를 인터넷에서 받음 → 폐쇄망에서 실패, 어차피 strict load 로 덮어씀).
  `original_ckpt/evaluator/vbench/raft/models/raft-things.pth` (21,108,000 B, sha256 fcfa4125d6418f4d…; VBench utils.py 의 dropbox models.zip 에서 raft-things 만 남김; code `baselines/VBench` @ fd18b3d0) — 읽는 code `utils_local/motive/dynamic_degree.py` (VBench Dynamic degree).
  두 폴더 모두 SOURCE.json. `ckpt_needs.json` 에 두 자리 추가, `ckpt_manifest.json` 은 `ckpt_manifest add --top …` 로 두 자리만 더함 (전체 make 는 하지 않음). Wan2.2-TI2V-5B-Diffusers·VideoPhy(-2) 평가기는 이미 있어 받지 않음.
- 2026-11-30 (사용자 승인 다운로드, MOTIVE 재구현의 VBench 6 차원 — research_log/motive_261129/VBENCH_ENV.md): VBench `vbench/utils.py` init_submodules 의 공식 URL 그대로, 자리 `original_ckpt/evaluator/vbench/<이름>/` (VBench 기본 cache ~/.cache/vbench 대신; 읽는 code `utils_local/motive/vbench_eval.py` --ckpt_root, env vbench).
  `dino/dino_vitbase16_pretrain.pth` (343,242,485 B, sha256 bf34ad0f…) + `dino/facebookresearch_dino_main/` (github facebookresearch/dino @ 7c446df5, torch.hub code, .git 지움) — subject_consistency;
  `clip/ViT-B-32.pt` (353,976,522 B, sha256 40d36571… = URL hash) · `clip/ViT-L-14.pt` (932,768,134 B, sha256 b8cca3fd… = URL hash) — background_consistency · aesthetic_quality;
  `aesthetic/sa_0_4_vit_l_14_linear.pth` (4,071 B, sha256 2cd4e60f…) — aesthetic_quality; `pyiqa/musiq_spaq_ckpt-358bb6af.pth` (108,610,983 B, sha256 358bb6af…) — imaging_quality;
  `amt/amt-s.pth` (12,038,359 B, sha256 07e7e034…) — motion_smoothness. dynamic_degree 는 2026-11-29 의 `raft/` 그대로. 다섯 폴더 모두 SOURCE.json (URL·크기·sha256·날짜).
  `ckpt_needs.json` 에 다섯 자리 추가 (+ raft 의 needed_by 에 motive/vbench_eval), `ckpt_manifest.json` 은 `ckpt_manifest add --top …` 로 다섯 자리만 더함 (전체 make 는 하지 않음).
- 2026-12-02 (받은 날 2026-11-29, 사용자 승인): `original_ckpt/evaluator/evalcrafter/{DOVER/{DOVER.pth,convnext_tiny_1k_224_ema.pth}, inception/pt_inception-2015-12-05-6726825d.pth, stable-diffusion-xl-base-1.0 (fp16 파일만, 6.5 GiB)}` 를 넣음 (EvalCrafter 지표). `ckpt_manifest.json` 에는 아직 적지 않음.
