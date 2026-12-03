# MOTIVE 재구현 설계 메모 (2026-11-29, code 만 — GPU 미실행)

논문: Wu et al., "Motion Attribution for Video Generation" (MOTIVE, arXiv 2601.08828, ICML 2026). 공식 code 없음.
project page: https://research.nvidia.com/labs/sil/projects/MOTIVE/

## 0. 논문에서 확인한 것 (HTML v2 §3–4.1) / 확인 못 한 것

| 항목 | 논문 | 이 구현 |
|---|---|---|
| L_mot | (1/F_v)·mean_{f,h,w}[W̃·L̃], L̃ = 위치별 (ε̂−ε*)² (Eq.15–16) | `--mot_reduce mean` (기본) = 논문 식. `max` = 프레임마다 max_{h,w} 후 평균 (지시서의 "본문 max" 해석; 논문 v2 에서는 mean 만 보임) |
| 예측 대상 | ε-prediction (Wan 의 flow-matching 은 언급 없음) | Wan2.2 는 flow matching → v = ε − x0 오차 (`v` 가 ε-오차와 상수배 관계가 아님: 내 해석, 기록) |
| 1/F | L_mot 안에 1/F, Eq.11 에서 ∇ 에도 1/F | L 에 1/F 한 번만 (∇ 의 1/F 는 L2 정규화 뒤 cos 에 영향 없음 → 같은 결과). F = latent frame 수? 원 frame 수? → 원 frame 수 F_v (=81) |
| motion mask | AllTracker A∈R^{F×H×W×4}, D_f = A[...,0:2], M_f=‖D_f‖, 전역 min-max (ζ=1e-6), bilinear → latent grid | 같음. AllTracker 는 frame 0 기준 dense track → D_f = frame 0 → f 변위 (`--flow_mode track0`, 논문 그대로). `delta` (D_f − D_{f−1}) 는 선택지. latent grid: Wan2.2 VAE 시간 4×·공간 16× → 시간은 causal 묶음 평균 (latent 0 ← frame 0, k ← 4k−3..4k), 공간 bilinear |
| t, ε | 고정 t_fix 하나, 고정 ε_fix (모든 train·query 공유) | t = 751 (지시서; 논문 v2 본문엔 값 없음) → σ = 0.751 (Wan timestep = 1000σ), ε = Generator(eps_seed) 한 번, 모든 clip 공유 |
| 투영 | Fastfood P = (1/(ξ√D')) S Q G Π Q B, D'=512 (Fig.5), L2 정규화, I = g̃_qᵀ g̃_n | §2 참고 (block Fastfood). |
| 선택 | MajVote_n = Σ_q 1[I(v_n, q) > τ], top-K; τ = 90 percentile (project page) | τ_q = query q 의 pool influence 90 percentile (query 마다), K = round(0.1·N). 동점: 평균 influence 큰 순 → id |
| query | 10 motion × 5 (Veo-3 생성, 공개 안 됨) | OpenVid caption keyword 로 고른 실제 clip (내 해석; pool 과 겹치지 않게 뺌) |
| FT | DiT 만, T5·VAE 고정, lr 1e-5, 480×832, 81 frame·16 fps; (요약본) AdamW, 1 epoch × 50 반복 | 같음. full FT = FSDP (offline H100×4), online A6000 은 LoRA (기능 확인용; 5B full FT 는 48 GB 에 안 들어감) |
| 평가 | VBench 6 dim (Dynamic degree 차이가 큼) + human | VideoPhy-2 SA·PC (+VideoPhy) + VBench Dynamic degree (VBench 공식 code + RAFT) |

## 1. 폴더·파일 (새 package `utils_local/motive/`)

| 파일 | 담당 | 하는 것 |
|---|---|---|
| `clip_io.py` | B | `load_clip(path, T, fps, H, W)` → uint8 [T,3,H,W] (fps 재표집: k 번째 frame = round(k·src_fps/fps), 짧은 변 resize + 가운데 crop) 또는 None (짧음). `PREP` 문자열 |
| `mask.py` | B | 순수 함수: `minmax(M, zeta)`, `latent_frame_groups(F, F_lat)`, `to_latent(W[F,H,W], F_lat, h, w)` |
| `flow.py` | B | AllTracker (baselines/alltracker, ckpt/original_ckpt/flow/alltracker/alltracker.pth) → `<flow_dir>/<id>.npz` {mask [F_lat,h,w] f16, mag_mean, mag_min, mag_max, flow_mode} |
| `fastfood.py` | B | block Fastfood JL 투영 (§2) |
| `latents.py` | B | clip → `<lat_dir>/<id>.pt` {latents [48,F_lat,H/16,W/16] f32, prompt_embeds bf16, caption, id, T, fps, H, W} (VAE·T5 = aux_data.make_encoder 와 같은 규약) |
| `grads.py` | B | clip 마다 g = ∇_θ L_mot (DiT 전부, bf16) → 투영 512 → L2 정규화 → `<grad_dir>/<id>.npy` (f32 [512]) + `<id>.json` (지문). `--mask motion|none` |
| `lists.py` | C | OpenVid csv → `queries.csv` (id, video, caption, motion_type, keyword), `pool.csv` (id, video, caption) |
| `select.py` | C | `motive` (influence + majority vote), `random`, `motion_mag`, `full` → `selected.csv` (id 열) + `selection.json` |
| `finetune.py` | C | `--mode full` (FSDP, torch.distributed, `--num_gpus`) / `--mode lora` (wan.inject, gen.py --lora 로 쓰임) |
| `gen_ft.py` | D | gen.py 를 그대로 부르되 full FT transformer 를 끼움 (gen.py 는 다른 thread 소유 → 고치지 않음) |
| `dynamic_degree.py` | D | VBench `DynamicDegree` (baselines/VBench) 로 영상마다 0/1 → jsonl, resume |
| `table.py` | D | arm 마다 VideoPhy-2 SA·PC·(VideoPhy)·Dynamic degree → 표 (평균 + 95% bootstrap CI, base 와 짝 차이 CI·부호 p) |
| `utils_local/check/tests/motive/` | 각자 | pytest (CPU) |
| `shells/others/data_curation/motive_body.sh` | D | 몸통 (단계: lists latents flow grads select ft gen eval table) |
| `shells/{online,offline}/exp_main/data_curation/{baselines,ours}/<arm>.sh` | D | arm 입구 (baselines: base, full_ft, random, motion_magnitude; ours: motive, motive_wo_motion_mask) + `make_table.sh`, `run_all.sh` |

공용 파일 (`multi_gpu.py`, `shard.py`, `train.py`, `gen.py`, `videophy_eval.py`, `_paths.sh`) 은 고치지 않는다 (읽기·import 만).

## 2. Fastfood (block) 투영

D ≈ 5×10⁹ 를 2^33 로 한 번에 padding 하면 34 GB → 고정 크기 block (기본 n = 2^22) 으로 나눔.
평평한 gradient x (parameter 를 `named_parameters` 순서로 이어 붙인 것) 의 block c (zero padding) 에 대해
  y_c = √(n/d) · R_c · Hₙ G_c Π_c Hₙ B_c x_c,   Hₙ = 정규화 Walsh–Hadamard (Hₙ Hₙ = I), B ±1, Π 순열, G 가우시안 대각 (E g² = 1), R_c = d 개 행 고르기
  y = Σ_c y_c  (block 들의 합 = 하나의 선형 JL 사상; E‖y‖² = ‖x‖²).
난수는 device 와 무관하게 정수 hash (counter-based: (seed, block, 역할, index) → 32 bit) 로 만듦 → CPU·GPU·GPU 수와 무관하게 같은 P.
Π = affine 순열 i ↦ (a·i + b) mod n (a 홀수, n = 2^k → 전단사), R_c = 다른 affine 순열의 앞 d 개.
G = hash 균등 → Box–Muller. 행렬을 저장하지 않음. 논문 식의 S·ξ 는 정규화 상수 → L2 정규화 뒤 cos 에 영향 없음 (기록).

## 3. 출력 자리

workdir/{online,offline}/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/
  _data/<data key>/record/{lists/, latents/, flow/<flow_mode>/}        arm 들이 함께 쓰는 입력 (pool·query latent, flow mask)
  <arm>/<k=v>/seed=S/record/{grads/{pool,query}/, selection/, train/, <setting>/…}   gradient·투영·선택 목록·학습 log
  <arm>/<k=v>/seed=S/results/{ckpt/, <setting>/}                      FT 가중치·생성 영상
  <arm>/<k=v>/seed=S/eval/{videophy,videophy2,dynamic_degree}/<setting>/  점수
  _tables/<setting>/<arms>_<hash>/                                     표
data key = pool=<N>/q=<Q>/res=<H>x<W>x<T>/fps=16 (규모가 다르면 폴더가 다름 → 섞이지 않음).
arm k=v: motive = mask=<flow_mode>/red=<mean|max>/t=751/proj=512/tau=90/frac=0.1/ft=<full|lora>/lr=1e-5/rep=<R>; 다른 arm 은 해당 key 만.

구현에서 바뀐 것 (2026-11-29, part D): gradient 는 arm 사이에 공유되므로 `_data/<data key>/record/grads/mask=…/red=…/t=…/proj=…/{pool,query}` 에 둠 (motive 와 w/o mask 는 mask= 값만 다름).
arm 폴더 = `<arm>/<data key>/<arm k=v>/ft=…/lr=…/rep=…/gb=…[/rank][/steps]/seed=S` (규모가 다른 실행이 섞이지 않게), base 는 `base/<data key 없음>`. 자세히는 SHELLS.md.

## 4. 규칙 대응

batch: latents·flow·grads 의 `--batch_size` (grads 는 per-sample gradient 라 backward 는 clip 하나씩; batch = 읽기·mask 준비 묶음), gen·VideoPhy 기존 batch.
resume: clip 마다 파일 (있고 지문 같으면 skip), FT 는 step checkpoint.
--num_gpus: latents·flow·grads·dynamic_degree = multi_gpu.run_on_gpus (항목 k → GPU k % N; clip 별 파일이라 merge = 다 있는지 확인), finetune = torch.distributed (global batch 고정, rank 마다 global batch 의 조각; N 과 무관하게 같은 data 순서).
결과 동치: clip 별 gradient 는 clip 하나만 보는 계산 (batch·shard 무관). FT 는 N 이 달라도 같은 sample·순서 (all-reduce 합산 순서에 따른 bf16 수치 차이만).
