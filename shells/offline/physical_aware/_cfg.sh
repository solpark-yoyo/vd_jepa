#!/bin/bash
# 주제 B offline 값 (H100 80 GB, image vd-jepa:h100 안에서). docker run 줄은 research_log/physical_aware/QUICKSTART_H100.md 1 절.
#   python: B_PYTHON 이 없으면 shells/others/_common.sh 가 image python (/ddiff-base/py3.10-torch2.9.0/.venv/bin/python) 을 고름.
#   값은 모두 환경변수로 덮어쓸 수 있음. 폴더 조립·python code 는 online 과 같음 (shells/others/physical_aware/).
#   SPLIT=Main        IntPhys 2 Main 전체 1,012 video (예산을 줄이려면 N_SCENES=<n> SCENE_SEED=0)
#   T=16 FPS=4        옛 exp_main 본 config 와 같은 측정 조건 (center window) → 결과 폴더 B1_scores/Main_T=16_fps=4
#   BATCH=4           VRAM 추정: 4090 에서 T=8 peak 가 batch 1 = 5,212 MiB, batch 2 = 9,223 MiB (video 하나 더에 ~4 GB);
#                     옛 기록 T=16 batch 1 = 15.4 GB → T=16 batch 4 ≈ 55–60 GB < 80 GB. 넘치면 measure.py 가 GPU OOM 에서
#                     jac_chunk 를 반으로 줄여 다시 하고, CPU 쪽 Jacobian 이 RAM 을 다 쓸 것 같으면 멈춤 (exit 75, 같은 명령으로 이어서).
#   B1_MAX_HOURS=18   measure 누적 wall 시간 상한 (b1_budget.json; 넘으면 '중단' exit 124 후 같은 명령으로 이어서)
#   NGPU=1            GPU 1 장 기준. NGPU=n 이면 measure 를 n 개 동시에 (shard k → GPU k, 또는 CUDA_VISIBLE_DEVICES 목록의 k 번째);
#                     docker run 의 --gpus 도 n 장으로. B2 는 shard 를 B2/scores_merged.jsonl 로 합쳐 씀.
#   GPU 를 혼자 쓰는 서버라 gpu_wait·양보 없음 (GPU_WAIT=1 YIELD_GPU=1 로 켤 수 있음).
MODE=offline
export SPLIT="${SPLIT:-Main}" T="${T:-16}" FPS="${FPS:-4}" BATCH="${BATCH:-4}" NGPU="${NGPU:-1}"
export B1_MAX_HOURS="${B1_MAX_HOURS:-18}" YIELD_GPU="${YIELD_GPU:-0}" GPU_WAIT="${GPU_WAIT:-0}"
export PYTHONNOUSERSITE=1
# B3·B4 (JEPA reward LoRA, Wan2.2-TI2V-5B; ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers 에 있어야 함 (4090 에는 vd_pgml 사본을 복사해 둠), 또는 WAN_CKPT=…):
#   PROMPTS 전부 (examples/assets/physical_aware/b3_prompts.txt, 지금 4 개) × N_SEEDS=8 = 32 video: prompt 안 reward 비교에 seed 가 여럿 필요.
#   480×832×49 frame, NFE=50, GEN_BATCH=4, CPU_OFFLOAD=1: 4090 의 256×448×17 batch 2 실측 (B3/gen_before/gen_log.csv) 에서 token 수 비례로
#     잡은 값 (token 560 → 5,070). 80 GB 에서 넘치면 GEN_BATCH=2.
#   LoRA STEPS=200 TRAIN_BATCH=4 RANK=16 LR=1e-4 (gradient checkpointing; online 학습 peak 실측은 B3/lora/train_log.csv).
#   JEPA JT=16 JSTRIDE=3 (49 frame 중 48 frame 을 16 장으로; B1 offline 과 같은 T), BATCH 는 위 B1 값 (4) 그대로.
export LIMIT_PROMPTS="${LIMIT_PROMPTS-0}" N_SEEDS="${N_SEEDS:-8}" GEN_H="${GEN_H:-480}" GEN_W="${GEN_W:-832}" GEN_T="${GEN_T:-49}" NFE="${NFE:-50}"
export GEN_BATCH="${GEN_BATCH:-4}" CPU_OFFLOAD="${CPU_OFFLOAD:-1}" STEPS="${STEPS:-200}" TRAIN_BATCH="${TRAIN_BATCH:-4}" RANK="${RANK:-16}"
export LR="${LR:-1e-4}" BETA="${BETA:-1.0}" JT="${JT:-16}" JSTRIDE="${JSTRIDE:-3}" GPU_LOCK="${GPU_LOCK-}"
# B5 (VJS-LoRA 가 생성 video 를 바꾸는지, PGML 식 지표; 몸통 shells/others/physical_aware/vjs_lora_pgml_eval_body.sh). H100 80 GB 값, 4090 에서는 돌리지 않음.
#   학습 생성: b5_train_prompts.txt 8 개 × B5_N_SEEDS=8 = 64 video (prompt 안 reward 비교에 seed 가 여럿 필요; B3 offline 과 같은 seed 수).
#   480×832×49, NFE=50, GEN_BATCH=4, CPU_OFFLOAD=1: B3 offline 과 같은 생성 조건 (4090 실측에서 token 수 비례로 잡은 값; 넘치면 B5_GEN_BATCH=2).
#   LoRA 200 step × batch 4 (64 video 를 12.5 epoch; B3 offline 과 같음), rank 16, lr 1e-4.
#   평가: b5_eval_prompts.csv 10 개 × B5_EVAL_SEEDS=2 = 짝 20 (online 의 2 배; 같은 seed 로 base·VJS-LoRA).
#   JEPA T=16 stride 3 (49 frame 중 48 장 → 16 장, B1 offline 과 같은 T), batch 4 (T=16 batch 4 ≈ 55–60 GB 추정, 위 B1 근거).
#   지표: CLIP L/14 (HF cache 에 없으면 b5_metrics 가 경고 후 CLIP 지표만 뺌, condition.json 의 clip_error), batch 8 (49 frame × 8 = 392 장).
export B5_LIMIT_PROMPTS="${B5_LIMIT_PROMPTS-0}" B5_N_SEEDS="${B5_N_SEEDS:-8}" B5_SEED0="${B5_SEED0:-0}"
export B5_EVAL_LIMIT="${B5_EVAL_LIMIT-0}" B5_EVAL_SEEDS="${B5_EVAL_SEEDS:-2}" B5_EVAL_SEED0="${B5_EVAL_SEED0:-1000}"
export B5_GEN_H="${B5_GEN_H:-480}" B5_GEN_W="${B5_GEN_W:-832}" B5_GEN_T="${B5_GEN_T:-49}" B5_NFE="${B5_NFE:-50}" B5_GEN_BATCH="${B5_GEN_BATCH:-4}"
export B5_STEPS="${B5_STEPS:-200}" B5_TRAIN_BATCH="${B5_TRAIN_BATCH:-4}" B5_RANK="${B5_RANK:-16}" B5_LR="${B5_LR:-1e-4}" B5_BETA="${B5_BETA:-1.0}"
export B5_JT="${B5_JT:-16}" B5_JSTRIDE="${B5_JSTRIDE:-3}" B5_JBATCH="${B5_JBATCH:-4}"
export B5_CLIP_MODEL="${B5_CLIP_MODEL-ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32}" B5_MET_BATCH="${B5_MET_BATCH:-8}"
# B6 (근사 JEPA-SCORE rSVD top-k 대 정확): offline B1 (Main 전체 1,012 video, T=16 fps=4) 의 목록·score 를 그대로 씀 (B6_EXTRA_B1 없음).
#   k=3,8,16 · p=2 · q=1 · seed 0 · eps_fd 1e-3: online 과 같은 근사 조건 (k 만 바꿔 정확과의 거리·비용 곡선).
#   B6_BATCH=4: B1 offline BATCH 와 같아 시간·VRAM 을 같은 batch 로 맞댐. VRAM 추정: 4090 T=8 실측 batch 1 = 4.05 GB, batch 2 = 6.7 GB
#     (video 하나 더에 ~2.7 GB, 가중치 ~1.2 GB) → T=16 은 token 2 배·attention 4 배라 video 당 ≤ ~11 GB → batch 4 ≈ 45 GB < 80 GB.
#   B6_MAX_HOURS=6: 4090 T=8 실측 k=3·8·16 합 ≈ 5 s/video → T=16 은 2–4 배 ≈ 10–20 s/video × 1,012 ≈ 3–6 h (H100 은 더 빠름); 넘으면 같은 명령으로 이어서.
#   B6_BS1_N=0: B1 offline 이 batch 4 라 batch 1 따로 잴 필요 없음.
export B6_KS="${B6_KS:-3,8,16}" B6_P="${B6_P:-2}" B6_Q="${B6_Q:-1}" B6_SEED="${B6_SEED:-0}" B6_EPS_FD="${B6_EPS_FD:-1e-3}"
export B6_BATCH="${B6_BATCH:-4}" B6_MAX_HOURS="${B6_MAX_HOURS:-6}" B6_EXTRA_B1="${B6_EXTRA_B1-}" B6_BS1_N="${B6_BS1_N:-0}"
# B5 선택 arm (B5_DRAFT=1): DRaFT K=1 LoRA (B3b draft.py). H100 80 GB:
#   200 step (B5 reward-weighted arm 의 200 step 과 같은 수; 64 짝 = 8 × seed 8 을 약 3 바퀴), batch 1 (480×832×49 rollout 메모리),
#   k=8 (rSVD top-8; 위쪽 singular value 를 더 많이 근사), p=2 q=1, offload 1 (폐쇄망 H100 OOM 으로 2026-11-19 변경).
export B5_DRAFT="${B5_DRAFT:-0}" B5_DRAFT_STEPS="${B5_DRAFT_STEPS:-200}" B5_DRAFT_BATCH="${B5_DRAFT_BATCH:-1}" B5_DRAFT_LR="${B5_DRAFT_LR:-1e-4}"
export B5_DRAFT_K="${B5_DRAFT_K:-8}" B5_DRAFT_P="${B5_DRAFT_P:-2}" B5_DRAFT_Q="${B5_DRAFT_Q:-1}" B5_DRAFT_OFFLOAD="${B5_DRAFT_OFFLOAD:-1}"
# B9 (LoRA loss 비교; 몸통 shells/others/physical_aware/lora_loss_arms_body.sh). H100 80 GB, 4090 에서는 DRY_RUN 만.
#   평가 = VideoREPA 표와 같은 VideoPhy 344 prompt 전부 × seed 1 (seed 1000) → arm 마다 짝 344.
#   생성 480×832×97 frame (24 fps 약 4 s), NFE 50, GEN_BATCH 2 (97 frame 은 49 frame 의 2 배 token → B5 offline 의 batch 4 를 반으로), offload 1.
#   정확 VJS: 4 fps · 16 frame = JT 16 · JSTRIDE 6 (24 fps 97 frame 의 가운데 96 frame), batch 4 (B1 offline T=16 batch 4 근거).
#   학습: b3c_train_clips.csv 20 clip 전부 (모두 ≥ 104 frame), 480×832×97 (생성과 같은 크기 → aprx_vjs 의 x̂0 VJS 도 4 fps·16 frame 으로 JT 16 · stride 6),
#     200 step × batch 1 (B3c·B5 offline 의 step 수; 20 clip 을 10 바퀴), rank 16, lr 1e-4, seed 0.
#     aprx_vjs_loss: k=8 (B5 offline DRaFT 와 같음), λ gradnorm 0.1, offload 1. videorepa: block 13, ds 1 (token 15×26 → teacher 240×416,
#     teacher token 48·15·26 = 18,720; TRD 행렬 18,720² fp32 ≈ 1.4 GB/개 — 넘치면 B9_REPA_DS 는 15 를 못 나누므로 B9_H/W 를 512×896 (ds 2) 로).
#   (2026-11-17 B9 전 loss 비교) arm 7 개: + vjs_rw (B3 꼴, 학습 clip 정확 VJS 가중) · vjs_rw_contrastive (B4 꼴) · vjs_draft (B3b 꼴 −S_k 만).
#     vjs_rw*: 가중치 = 학습 clip (실제 OpenVid) 의 정확 VJS (window start, T B9_JT stride B9_JSTRIDE), 그룹 all (caption 이 clip 마다 달라 caption 그룹은 w=1),
#     β 1 · sign 1 (B3·B5 BETA 와 같음).
export B9_ARMS="${B9_ARMS:-baseline,base,videorepa,aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft}"
export B9_RW_BETA="${B9_RW_BETA:-1.0}" B9_RW_SIGN="${B9_RW_SIGN:-1}" B9_RW_GROUP="${B9_RW_GROUP:-all}" B9_MIN_PAIRS="${B9_MIN_PAIRS:-6}"
export B9_PROXY_ARM="${B9_PROXY_ARM:-aprx_vjs_loss}"
export B9_CLIPS="${B9_CLIPS-0}" B9_H="${B9_H:-480}" B9_W="${B9_W:-832}" B9_T="${B9_T:-97}"
export B9_STEPS="${B9_STEPS:-200}" B9_BATCH="${B9_BATCH:-1}" B9_RANK="${B9_RANK:-16}" B9_LR="${B9_LR:-1e-4}" B9_SEED="${B9_SEED:-0}" B9_OFFLOAD="${B9_OFFLOAD:-1}"
export B9_VJS_LAMBDA_MODE="${B9_VJS_LAMBDA_MODE:-gradnorm}" B9_VJS_LAMBDA0="${B9_VJS_LAMBDA0:-0.1}" B9_VJS_K="${B9_VJS_K:-8}" B9_VJS_P="${B9_VJS_P:-2}"
export B9_VJS_Q="${B9_VJS_Q:-1}" B9_VJS_SIGN="${B9_VJS_SIGN:-1}" B9_VJS_JT="${B9_VJS_JT:-16}" B9_VJS_JSTRIDE="${B9_VJS_JSTRIDE:-6}"
export B9_REPA_TEACHER="${B9_REPA_TEACHER:-VideoMAEv2}" B9_REPA_LAYER="${B9_REPA_LAYER:-13}" B9_REPA_DS="${B9_REPA_DS:-1}"
export B9_REPA_COEF="${B9_REPA_COEF:-0.5}" B9_REPA_MARGIN="${B9_REPA_MARGIN:-0.1}"
# B2c 전체 평가 (사용자 2026-11-17): VideoREPA 평가 방법 그대로 = VideoPhy 공식 344 prompt 전체 (LIMIT 0) · prompt 당 1 영상 · seed 42 · 판정 SA%·PC% (≥0.5 비율). online 은 B2c_vp10 (10 prompt) 로 작게.
export B9_EVAL_LIMIT="${B9_EVAL_LIMIT-0}" B9_EVAL_SEEDS="${B9_EVAL_SEEDS:-1}" B9_EVAL_SEED0="${B9_EVAL_SEED0:-42}"
export B9_GEN_H="${B9_GEN_H:-480}" B9_GEN_W="${B9_GEN_W:-832}" B9_GEN_T="${B9_GEN_T:-97}" B9_NFE="${B9_NFE:-50}" B9_GEN_BATCH="${B9_GEN_BATCH:-2}"
export B9_VP_BATCH="${B9_VP_BATCH:-8}" B9_VP2="${B9_VP2:-1}" B9_JT="${B9_JT:-16}" B9_JSTRIDE="${B9_JSTRIDE:-6}" B9_JBATCH="${B9_JBATCH:-4}"
export B9_CLIP_MODEL="${B9_CLIP_MODEL-ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32}" B9_MET_BATCH="${B9_MET_BATCH:-8}"
# B14 (motion loss LoRA: pgml_loss·pgml_trans_loss·ours_trans_loss; 몸통 shells/others/physical_aware/motion_loss_lora_body.sh, 2026-11-17).
#   학습 = offline B9 와 같은 값 (clip·step·rank·lr·해상도·seed), λ = 주제 A λ(s) = 0.1·(1−σ) (sched). 평가 = VideoPhy 공식 344 prompt 전체 × seed 42 (prompt 당 1),
#   생성 = B9 offline 생성 값. 표의 다른 arm (B9 offline baseline·base·videorepa…) 은 B14_EXT_ARMS=<code 이름>=<method 설정 폴더>,… 로 (기본 비움).
#   B14_PROMPT_SET = 평가 설정 이름의 prompt 묶음 (vp344 = videophy.txt 전체; 폴더 = shells/others/_paths.sh wd_setting)
export B14_ARMS="${B14_ARMS:-pgml_loss,pgml_trans_loss,ours_trans_loss}"
export B14_CLIPS_CSV="${B14_CLIPS_CSV:-${B9_CLIPS_CSV:-}}" B14_CLIPS="${B14_CLIPS:-${B9_CLIPS}}" B14_H="${B14_H:-${B9_H}}" B14_W="${B14_W:-${B9_W}}" B14_T="${B14_T:-${B9_T}}"
export B14_STEPS="${B14_STEPS:-${B9_STEPS}}" B14_BATCH="${B14_BATCH:-${B9_BATCH}}" B14_RANK="${B14_RANK:-${B9_RANK}}" B14_LR="${B14_LR:-${B9_LR}}" B14_SEED="${B14_SEED:-${B9_SEED}}"
export B14_LAMBDA_MODE="${B14_LAMBDA_MODE:-sched}" B14_LAMBDA0="${B14_LAMBDA0:-0.1}" B14_GATE="${B14_GATE:-d}"
export B14_PROMPTS="${B14_PROMPTS:-$(ROOT="${ROOT:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)}"; source "$(dirname "${BASH_SOURCE[0]}")/../../others/_paths.sh" > /dev/null && baseline_dir VideoREPA evaluation/videophy/videophy.txt)}"   # 공식 repo 자리 = baseline_dir
export B14_EVAL_SEEDS="${B14_EVAL_SEEDS:-1}" B14_EVAL_SEED0="${B14_EVAL_SEED0:-42}" B14_PROMPT_SET="${B14_PROMPT_SET:-vp344}" B14_TABLE_TAG="${B14_TABLE_TAG:-main}"
export B14_GEN_H="${B14_GEN_H:-${B9_GEN_H}}" B14_GEN_W="${B14_GEN_W:-${B9_GEN_W}}" B14_GEN_T="${B14_GEN_T:-${B9_GEN_T}}" B14_NFE="${B14_NFE:-${B9_NFE}}" B14_GEN_BATCH="${B14_GEN_BATCH:-${B9_GEN_BATCH}}"
export B14_VP_BATCH="${B14_VP_BATCH:-${B9_VP_BATCH}}" B14_VP2="${B14_VP2:-1}" B14_EXT_ARMS="${B14_EXT_ARMS-}"
# B13 (WMReward V-JEPA 2 surprise Best-of-N, 학습 없음; 몸통 shells/others/physical_aware/wmreward_bon_body.sh). wmreward_bon_improves_phys.sh 와 front-end wmreward_wan22.sh 가 같이 씀.
export B13_ARM="${B13_ARM:-wmreward_bon}" B13_N_CAND="${B13_N_CAND:-4}" B13_SEED_STRIDE="${B13_SEED_STRIDE:-1000}"
export B13_SCORE_BATCH="${B13_SCORE_BATCH:-4}" B13_VP_BATCH="${B13_VP_BATCH:-2}" B13_JBATCH="${B13_JBATCH:-2}" B13_MET_BATCH="${B13_MET_BATCH:-4}"
export B13_CLIP_MODEL="${B13_CLIP_MODEL-${B9_CLIP_MODEL}}" B13_VJS="${B13_VJS:-1}" B13_TABLE="${B13_TABLE:-1}"
export B13_TABLE_ARMS="${B13_TABLE_ARMS:-baseline,base,videorepa,${B13_ARM},aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft}"
export B13_TABLE_REFS="${B13_TABLE_REFS:-videorepa,${B13_ARM},base,baseline}"
# VJS triplet 선호 학습 (vjs_triplet_*; 2026-11-24) offline 본 config: 생성 480×832×97 NFE 50, 정확 VJS T 16 stride 6 (B20 fullcfg 와 같음). 나머지는 online 과 같음.
export TP_N_PROMPTS="${TP_N_PROMPTS:-100}" TP_SEEDS="${TP_SEEDS:-4}" TP_SEED0="${TP_SEED0:-0}" TP_H="${TP_H:-480}" TP_W="${TP_W:-832}" TP_T="${TP_T:-97}" TP_NFE="${TP_NFE:-50}"
export TP_JT="${TP_JT:-16}" TP_JS="${TP_JS:-6}" TP_VJS_SIGN="${TP_VJS_SIGN:-1}" TP_SMALL_FRAC="${TP_SMALL_FRAC:-0.5}" TP_RAND_SEED="${TP_RAND_SEED:-0}" TP_MAX_JACCARD="${TP_MAX_JACCARD:-0.5}"
export TP_STEPS="${TP_STEPS:-200}" TP_BATCH="${TP_BATCH:-2}" TP_RANK="${TP_RANK:-16}" TP_LR="${TP_LR:-5e-5}" TP_SEED="${TP_SEED:-0}" TP_BETA="${TP_BETA:-5000}"
export TP_EVAL_SET="${TP_EVAL_SET:-vpfirst100}" TP_EVAL_SEED="${TP_EVAL_SEED:-42}" TP_EVAL_SEEDS="${TP_EVAL_SEEDS:-1}"
export TP_GEN_H="${TP_GEN_H:-${TP_H}}" TP_GEN_W="${TP_GEN_W:-${TP_W}}" TP_GEN_T="${TP_GEN_T:-${TP_T}}" TP_GEN_BATCH="${TP_GEN_BATCH:-1}" TP_CPU_OFFLOAD="${TP_CPU_OFFLOAD:-0}"
export TP_JBATCH="${TP_JBATCH:-2}" TP_VP_BATCH="${TP_VP_BATCH:-4}" TP_MET_BATCH="${TP_MET_BATCH:-4}" TP_VP2="${TP_VP2:-1}" TP_IDLE_CHECKS="${TP_IDLE_CHECKS:-0}"
export TP_G="${TP_G:-4}" TP_G_NFE="${TP_G_NFE:-10}" TP_G_KL="${TP_G_KL:-0.004}" TP_G_CLIP="${TP_G_CLIP:-1e-4}" TP_G_LR="${TP_G_LR:-1e-4}" TP_G_EPOCHS="${TP_G_EPOCHS:-1}"
export TP_G_NOISE="${TP_G_NOISE:-0.7}" TP_G_ITERS="${TP_G_ITERS:-0}"
# 실영상 (SSv2) triplet DB·DPO (2026-11-25): template 100 × 실영상 4, 정확 VJS T16 4 fps, DPO 입력 = 480×832 (비율 유지 pad) × 49 frame (12 fps 원본)
export TR_CHUNKS="${TR_CHUNKS:-00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19}" TR_N="${TR_N:-100}" TR_K="${TR_K:-4}" TR_MIN_FRAMES="${TR_MIN_FRAMES:-49}"
export TR_JT="${TR_JT:-16}" TR_FPS="${TR_FPS:-4}" TR_H="${TR_H:-480}" TR_W="${TR_W:-832}" TR_T="${TR_T:-49}" TR_ENC_BATCH="${TR_ENC_BATCH:-1}"
# offline 그룹 상대 학습 (실영상 DB 로 "GRPO", 2026-11-25): loss adv (A_i·(r_i − r̄) 의 −logσ) · step 당 그룹 1 (= 4 영상; DPO batch 2 짝과 같은 latent 수)
export TP_GR_LOSS="${TP_GR_LOSS:-adv}" TP_GR_GPS="${TP_GR_GPS:-1}"
