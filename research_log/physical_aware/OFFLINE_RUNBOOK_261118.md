# 폐쇄망 정석 설정 실행 안내 (2026-11-18)

**결론: ROOT 에서 `preflight_official.sh` 가 exit 0 이 된 뒤 `official_all_models.sh` 한 줄로 돈다. 끊기면 같은 명령.**

## 1. 순서 (ROOT 에서, 순서대로)

| 단계 | 명령 | 비고 |
|---|---|---|
| 준비 | `export B_PYTHON=<image python> CUDA_VISIBLE_DEVICES=0` (image 가 아니면 생략: conda env vd) | PhysVid·PhyGenBench 용 env 는 `PHYSVID_PYTHON` · `PGB_PY` · `PGB_IV2_PY` (기본 `~/anaconda3/envs/{physvid,phygen,phygen_iv2}`) |
| 점검 | `bash shells/others/check/preflight_official.sh` | 읽기만 (GPU·network 없음). `MODELS="wan21" bash …` 로 일부만. 없으면 exit 1 |
| 변환 | `bash shells/others/check/convert_wan21_diffusers.sh` | Wan2.1 변환본이 없을 때만 (CPU, 약 18 GB). 입력 = Wan2.1-T2V-1.3B 원본 + Wan2.2-5B text_encoder. ckpt 전송 중에는 돌리지 않음 |
| Dry-run | `DRY_RUN=1 bash shells/offline/exp_main/_all/official_all_models.sh` | 명령만 출력 |
| 본 실험 | `bash shells/offline/exp_main/_all/official_all_models.sh` | `MODELS="wan wan21 cogvideox"` 중 고르기, `ONLY="baseline physvid"` 로 method 고르기 |
| 표 | `bash shells/offline/exp_main/lora_phys_gain/table_{wan,wan21,cogvideox}.sh` | run_all 이 끝에서 이미 부름. 다시 만들 때만 (CPU) |
| 논문 본 표 (1.3B) | `bash shells/offline/exp_main/_all/main_table_wan21.sh` | baseline · PhysVid + ours 5 개만 (base · VideoREPA · PGML 계열 제외) |

## 2. 바탕 모델별 정석 설정

| 항목 | Wan2.2-TI2V-5B | Wan2.1-T2V-1.3B | CogVideoX-5B |
|---|---|---|---|
| 해상도×frame | 704×1280×121 | 480×832×81 | 480×720×49 |
| step · CFG | 50 · 5 | 50 · 6 | 50 · 6 (dynamic, DPM trailing) |
| flow shift · fps | 5 · 24 | 8 · 16 | – · 8 |
| 학습 | clip 20 전체 · 200 step | 같음 | 같음, LoRA r128 · α64 |
| 바탕 폴더 (`ckpt/original_ckpt/ours/`) | `Wan2.2-TI2V-5B-Diffusers` | `Wan2.1-T2V-1.3B-Diffusers` (변환본) | `CogVideoX-5b` |
| 결과 `workdir/` | `Wan2.2-TI2V-5B-Diffusers/` | `Wan2.1-T2V-1.3B-Diffusers/` | `CogVideoX-5b/` |
| 별도 baseline | – | PhysVid (`physvid_wan21.sh`) | VideoREPA 공개 LoRA (`videorepa_released_cogvideox.sh`, `…official…` 은 공식 값 고정) |

출처: `official_all_models.sh` 머리말, `bench_all.sh`, `_wan21_env.sh`, `_wan22_official_env.sh`, `cog_method.sh`. 평가 seed 42, prompt 당 영상 1, 생성 batch 는 `GEN_BATCH`.

## 3. 벤치마크별 prompt 수 (offline)

| 벤치마크 | prompt | 자산 | 비고 |
|---|---|---|---|
| VideoPhy | 344 | `baselines/VideoREPA/evaluation/videophy/videophy.txt` (2026-11-27 전 `utils_local/third_party/`) | method shell 이 학습 뒤 바로 평가 |
| VideoPhy-2 | 590 | `examples/assets/physical_aware/videophy2/full.csv` | `run_bench_<model>.sh` 가 자기 prompt 로 따로 생성 (CogVideoX 는 긴 prompt `upsampled_caption`) |
| PhyGenBench | 160 | `examples/assets/physical_aware/phygenbench/full.csv` | 위와 같음 |

## 4. 결과 폴더

| 무엇 | 자리 |
|---|---|
| 영상 | `workdir/<ckpt>/<method>/…/results/<setting>/` |
| 점수 | `workdir/<ckpt>/<method>/…/eval/physical_aware/{videophy,videophy2,phygenbench}/<setting>/` |
| 기록 | `…/record/<setting>/` (gen/, captions.csv, 점수 원값) |
| 표 | `workdir/<ckpt>/_tables/physical_aware/videophy/<setting>/main/main_table.{csv,md,json}` |
| 실행 판정·log | `workdir/<ckpt>/_runs/physical_aware/<method>/` |
| LoRA | `ckpt/lora_ckpt/…` |

setting 예: `vp344_seed42_704x1280x121`, `vp2_590_seed42_<HxWxT>`, `pgb160_seed42_<HxWxT>`.

## 5. 끊겼을 때 · 한계

| 상황 | 처리 |
|---|---|
| kill · Ctrl-C · 시간 초과 (exit 130) | **같은 명령**을 다시: 끝난 학습 step (resume.pt) · 영상 · 점수는 건너뜀. 일부 method 만 실패했으면 `[all] 실패: …` 로 알려 주므로 같은 명령 |
| 실행 중 shell 수정 | 금지 (bash 가 이어 읽음). 끝난 뒤에 고침 |
| PhyGenBench | **GPT-4o 없는 공개 모델 경로** (hf_hub 의 8 모델: CLIP L/14 · L/14-336 · clip-flant5-xxl · flan-t5-xxl config · llava-next-interleave · siglip · InternVideo2 · bert). 논문의 GPT-4o 판 점수와 같지 않으므로 표에 이 사실을 적음 |
| 실행 환경 | PhysVid 생성은 env `physvid` (py3.12, torch 2.7.1), 평가는 `vd`; PhyGenBench 는 `phygen` + `phygen_iv2` |

## 6. preflight 가 보는 것

| 구역 | 항목 |
|---|---|
| 1 바탕 | Wan2.2-5B · Wan2.1 원본 · Wan2.1 변환본 · CogVideoX-5b (shard 전부) · V-JEPA 2 · VideoMAEv2 teacher (`vit_b_k710_dl_from_giant.pth`) |
| 2 평가기 | videocon_physics · videophy_2_auto · PhyGenBench hf_hub 8 모델 + CLIP 폴더 |
| 3 baseline | physvid.pt · VideoLLaMA3-7B · VideoREPA-5B 공개 LoRA |
| 4 env | vd · phygen · phygen_iv2 · physvid 의 핵심 패키지 import, ffmpeg |
| 5·6 자산 | prompt 344 · 590 · 160, 학습 clip csv 20 개와 영상 |
