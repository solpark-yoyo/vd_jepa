#!/bin/bash
# 주제 B online 값 (RTX 4090 24 GB 공용 서버, conda env vd). 목적 = code 가 결과 파일까지 도는지 확인 → 아주 작은 config.
#   값은 모두 환경변수로 덮어쓸 수 있음. 폴더 조립·python code 는 offline 과 같음 (shells/others/physical_aware/).
#   기본: Main 의 앞 scene 2 개 = 4 짝 = 8 video (타당 4·위반 4, complete quartet 2 개), T=8 fps=4, BATCH=2 (4090 peak 9.2 GB, video 당 약 58 s).
#   더 작게: LIMIT_SCENES=1 (2 짝 = 4 video).
#   GPU: 시작 전 gpu_wait (다른 compute process 가 없고 메모리가 빈 상태가 IDLE_CHECKS 번 연속; 기본 3 × 20 s),
#        측정 중 batch 사이에 다른 compute process 가 보이면 양보하고 exit 75 (YIELD_GPU=1), nice 10.
MODE=online
export SPLIT="${SPLIT:-Main}" LIMIT_SCENES="${LIMIT_SCENES-2}" T="${T:-8}" FPS="${FPS:-4}" BATCH="${BATCH:-2}"
export B1_MAX_HOURS="${B1_MAX_HOURS:-1}" YIELD_GPU="${YIELD_GPU:-1}" GPU_WAIT="${GPU_WAIT:-1}" NICE="${NICE-10}"
export IDLE_CHECKS="${IDLE_CHECKS:-3}" IDLE_INTERVAL="${IDLE_INTERVAL:-20}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES-0}"
export B_PYTHON="${B_PYTHON:-$(conda info --base 2>/dev/null || echo "${HOME}/anaconda3")/envs/${CONDA_ENV:-vd}/bin/python}"
export PYTHONNOUSERSITE=1
[[ -w "${TMPDIR:-/tmp}" ]] || export TMPDIR="${HOME}/tmp"   # 이 서버는 TMPDIR=/home/pip-cache (쓰기 불가)
[[ "${DRY_RUN:-0}" == 1 ]] || mkdir -p "${TMPDIR:-/tmp}" 2>/dev/null
# B3·B4 (JEPA reward LoRA, Wan2.2-TI2V-5B): prompt 2 × seed 2 = 4 video, 256×448×17 frame, 20 step, LoRA rank 16 · 2 step · batch 2,
#   JEPA T=8 stride 2 (17 frame 안의 16 frame). Wan ckpt 는 이 4090 에서 vd_pgml 의 것을 읽기만 (WAN_CKPT).
#   GPU 단계는 GPU_LOCK 파일로 다른 주제 세션과 번갈아. B2 online 은 '아니오' 라 B3·B4 online 시험은 FORCE=1 로.
export LIMIT_PROMPTS="${LIMIT_PROMPTS-2}" N_SEEDS="${N_SEEDS:-2}" GEN_H="${GEN_H:-256}" GEN_W="${GEN_W:-448}" GEN_T="${GEN_T:-17}" NFE="${NFE:-20}"
export GEN_BATCH="${GEN_BATCH:-2}" CPU_OFFLOAD="${CPU_OFFLOAD:-1}" STEPS="${STEPS:-2}" TRAIN_BATCH="${TRAIN_BATCH:-2}" RANK="${RANK:-16}"
export LR="${LR:-1e-4}" BETA="${BETA:-1.0}" JT="${JT:-8}" JSTRIDE="${JSTRIDE:-2}"
export GPU_LOCK="${GPU_LOCK-${HOME}/tmp/gpu4090.lock}"
d="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)/../../vd_pgml/ori_vd_pgml_0/ckpt/original_ckpt/Wan2.2-TI2V-5B-Diffusers"
[[ -z "${WAN_CKPT:-}" && ! -f "$(dirname "${BASH_SOURCE[0]}")/../../../ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/model_index.json" && -f "${d}/model_index.json" ]] && export WAN_CKPT="${d}"
# B5 (VJS-LoRA 가 생성 video 를 바꾸는지, PGML 식 지표; 몸통 shells/others/physical_aware/vjs_lora_pgml_eval_body.sh). 목표 = 4090 GPU 합 약 1 시간.
#   B3 online 실측 (256×448×17, NFE 20): 생성 batch 2 에서 video 당 8.6–18.7 s·peak 11.3 GB, model load 1–3 분; JEPA T=8 batch 2 에서
#   video 당 58.6 s·9.2 GB; LoRA step 0.9–3.4 s·10.7 GB.
#   학습: b5_train_prompts.txt 8 개 × seed 2 = 16 video → 생성 ≈ 16×10 s + load 2 분 ≈ 5 분, JEPA ≈ 16×58.6 s ≈ 16 분,
#         LoRA 40 step (batch 2 → 16 video 를 5 epoch) ≈ 40×2.5 s + load 2 분 ≈ 4 분.
#   평가: b5_eval_prompts.csv 10 개 × seed 1 (seed 1000) = base 10 + VJS-LoRA 10 → 생성 ≈ 2×(10×10 s + 2 분) ≈ 7 분, JEPA ≈ 20×58.6 s ≈ 20 분,
#         PGML 식 지표 (LPMC·PGML translation + CLIP L/14) ≈ 몇 분.  합 ≈ 52–55 분 → 해상도·step 은 A1 과 같게 (올리지 않음).
export B5_LIMIT_PROMPTS="${B5_LIMIT_PROMPTS-0}" B5_N_SEEDS="${B5_N_SEEDS:-2}" B5_SEED0="${B5_SEED0:-0}"
export B5_EVAL_LIMIT="${B5_EVAL_LIMIT-0}" B5_EVAL_SEEDS="${B5_EVAL_SEEDS:-1}" B5_EVAL_SEED0="${B5_EVAL_SEED0:-1000}"
export B5_GEN_H="${B5_GEN_H:-256}" B5_GEN_W="${B5_GEN_W:-448}" B5_GEN_T="${B5_GEN_T:-17}" B5_NFE="${B5_NFE:-20}" B5_GEN_BATCH="${B5_GEN_BATCH:-2}"
export B5_STEPS="${B5_STEPS:-40}" B5_TRAIN_BATCH="${B5_TRAIN_BATCH:-2}" B5_RANK="${B5_RANK:-16}" B5_LR="${B5_LR:-1e-4}" B5_BETA="${B5_BETA:-1.0}"
export B5_JT="${B5_JT:-8}" B5_JSTRIDE="${B5_JSTRIDE:-2}" B5_JBATCH="${B5_JBATCH:-2}"
export B5_CLIP_MODEL="${B5_CLIP_MODEL-openai/clip-vit-large-patch14}" B5_MET_BATCH="${B5_MET_BATCH:-4}"
# B6 (근사 JEPA-SCORE rSVD top-k 대 정확, IntPhys 2): B1 online 8 video (complete quartet 2) + online_n10 의 10 video (5 짝) = 18 video, T=8 fps=4
#   (B1 과 같은 frame). k=3,8,16 · p=2 · q=1 · seed 0 · eps_fd 1e-3 (a5 V-JEPA 판), B6_BATCH=2 (B1 online 과 같게), 시간 상한 1 h. GPU 는 GPU_LOCK flock.
export B6_KS="${B6_KS:-3,8,16}" B6_P="${B6_P:-2}" B6_Q="${B6_Q:-1}" B6_SEED="${B6_SEED:-0}" B6_EPS_FD="${B6_EPS_FD:-1e-3}"
export B6_BATCH="${B6_BATCH:-2}" B6_MAX_HOURS="${B6_MAX_HOURS:-1}" B6_EXTRA_B1="${B6_EXTRA_B1-workdir/_analysis/physical_aware/B1_n10}"
#   B6_BS1_N=4: 앞 4 video 를 batch 1 로 한 번 더 재서 (B6_approx_bs1/) 정확 B1 의 batch 1 시간·VRAM (56 s, 5.2 GB) 과 같은 batch 로 맞댐.
export B6_BS1_N="${B6_BS1_N:-4}"
# B5 선택 arm (B5_DRAFT=1): DRaFT K=1 LoRA (B3b draft.py) 를 B5 학습 prompt (8 × seed 2 = 16 짝, 40 step = 2.5 바퀴) 로.
#   B3b online 실측: step 15–17 s (batch 1, transformer offload), peak 14.5 GB → 40 step ≈ 11 분 + load 약 3 분; 평가 생성·JEPA·지표 10 video ≈ 15 분.
#   k=3 p=2 q=1 (rSVD top-3, B3b online 과 같음). 기본 0 = B5 는 reward-weighted arm 하나만 (이전과 같음).
export B5_DRAFT="${B5_DRAFT:-0}" B5_DRAFT_STEPS="${B5_DRAFT_STEPS:-40}" B5_DRAFT_BATCH="${B5_DRAFT_BATCH:-1}" B5_DRAFT_LR="${B5_DRAFT_LR:-1e-4}"
export B5_DRAFT_K="${B5_DRAFT_K:-3}" B5_DRAFT_P="${B5_DRAFT_P:-2}" B5_DRAFT_Q="${B5_DRAFT_Q:-1}" B5_DRAFT_OFFLOAD="${B5_DRAFT_OFFLOAD:-1}"
# B9 (LoRA loss 비교; 몸통 shells/others/physical_aware/lora_loss_arms_body.sh). online = code 가 표까지 도는지 보는 아주 작은 config (4090, 약 1 시간 안).
#   학습: B3c 와 같은 clip latent (b3c_train_clips.csv 앞 2 개, 256×448×17; datasets/physical_aware/aux_latents/wan22_256x448_T=17 을 같이 씀),
#     arm 마다 3 step × batch 1, rank 16, lr 1e-4, seed 0 (모든 arm 같은 clip 순서·noise·σ·초기 LoRA).
#     aprx_vjs_loss: B3c online 과 같은 λ gradnorm λ0 0.1, k=3 p=2 q=1, JEPA T 8 stride 2, transformer offload 1 (B3c online 실측 peak 안).
#     videorepa: VideoREPA 기본 teacher VideoMAEv2 ViT-B, coef 0.5, margin 0.1; align block 13/30 (CogVideoX 18/42 비례), ds 1 (token 8×14 = teacher 128×224).
#   평가: VideoPhy prompt (videophy.txt) 앞 2 개 × seed 1 (seed 1000), 256×448×17 NFE 20 (B5 online 과 같은 생성 조건), GEN_BATCH 2.
#     VideoPhy (VideoCon-Physics) + VideoPhy-2 (AutoRater) batch 2, 정확 VJS T 8 stride 2 (17 frame 안의 16 frame, B5 와 같음), b5 지표 CLIP L/14.
#   판정 arm = aprx_vjs_loss (− base). 짝 2 개라 online 판정은 '판단 불가' 가 정상 (짝 < 6).
#   (2026-11-17 B9 전 loss 비교) arm 7 개: + vjs_rw (B3 꼴, 학습 clip 정확 VJS 가중) · vjs_rw_contrastive (B4 꼴) · vjs_draft (B3b 꼴 −S_k 만).
#     vjs_rw*: 가중치 = 학습 clip (실제 OpenVid) 의 정확 VJS (window start, T B9_JT stride B9_JSTRIDE), 그룹 all (caption 이 clip 마다 달라 caption 그룹은 w=1),
#     β 1 · sign 1 (B3·B5 BETA 와 같음).
#     online 평가 prompt 8 (판정 짝 ≥ 6 을 넘기는 여유; 7 arm × 8 video).
export B9_ARMS="${B9_ARMS:-baseline,base,videorepa,aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft}"
export B9_RW_BETA="${B9_RW_BETA:-1.0}" B9_RW_SIGN="${B9_RW_SIGN:-1}" B9_RW_GROUP="${B9_RW_GROUP:-all}" B9_MIN_PAIRS="${B9_MIN_PAIRS:-6}"
export B9_PROXY_ARM="${B9_PROXY_ARM:-aprx_vjs_loss}"
export B9_CLIPS="${B9_CLIPS-2}" B9_H="${B9_H:-256}" B9_W="${B9_W:-448}" B9_T="${B9_T:-17}"
export B9_STEPS="${B9_STEPS:-3}" B9_BATCH="${B9_BATCH:-1}" B9_RANK="${B9_RANK:-16}" B9_LR="${B9_LR:-1e-4}" B9_SEED="${B9_SEED:-0}" B9_OFFLOAD="${B9_OFFLOAD:-1}"
export B9_VJS_LAMBDA_MODE="${B9_VJS_LAMBDA_MODE:-gradnorm}" B9_VJS_LAMBDA0="${B9_VJS_LAMBDA0:-0.1}" B9_VJS_K="${B9_VJS_K:-3}" B9_VJS_P="${B9_VJS_P:-2}"
export B9_VJS_Q="${B9_VJS_Q:-1}" B9_VJS_SIGN="${B9_VJS_SIGN:-1}" B9_VJS_JT="${B9_VJS_JT:-8}" B9_VJS_JSTRIDE="${B9_VJS_JSTRIDE:-2}"
export B9_REPA_TEACHER="${B9_REPA_TEACHER:-VideoMAEv2}" B9_REPA_LAYER="${B9_REPA_LAYER:-13}" B9_REPA_DS="${B9_REPA_DS:-1}"
export B9_REPA_COEF="${B9_REPA_COEF:-0.5}" B9_REPA_MARGIN="${B9_REPA_MARGIN:-0.1}"
export B9_EVAL_LIMIT="${B9_EVAL_LIMIT-8}" B9_EVAL_SEEDS="${B9_EVAL_SEEDS:-1}" B9_EVAL_SEED0="${B9_EVAL_SEED0:-1000}"
export B9_GEN_H="${B9_GEN_H:-256}" B9_GEN_W="${B9_GEN_W:-448}" B9_GEN_T="${B9_GEN_T:-17}" B9_NFE="${B9_NFE:-20}" B9_GEN_BATCH="${B9_GEN_BATCH:-2}"
export B9_VP_BATCH="${B9_VP_BATCH:-2}" B9_VP2="${B9_VP2:-1}" B9_JT="${B9_JT:-8}" B9_JSTRIDE="${B9_JSTRIDE:-2}" B9_JBATCH="${B9_JBATCH:-2}"
export B9_CLIP_MODEL="${B9_CLIP_MODEL-ckpt/original_ckpt/evaluator/phyeval/pgml/clip-vit-base-patch32}" B9_MET_BATCH="${B9_MET_BATCH:-4}"
# B13 (WMReward V-JEPA 2 surprise Best-of-N, 학습 없음; 몸통 shells/others/physical_aware/wmreward_bon_body.sh). wmreward_bon_improves_phys.sh 와 front-end wmreward_wan22.sh 가 같이 씀.
export B13_ARM="${B13_ARM:-wmreward_bon}" B13_N_CAND="${B13_N_CAND:-4}" B13_SEED_STRIDE="${B13_SEED_STRIDE:-1000}"
export B13_SCORE_BATCH="${B13_SCORE_BATCH:-4}" B13_VP_BATCH="${B13_VP_BATCH:-2}" B13_JBATCH="${B13_JBATCH:-2}" B13_MET_BATCH="${B13_MET_BATCH:-4}"
export B13_CLIP_MODEL="${B13_CLIP_MODEL-${B9_CLIP_MODEL}}" B13_VJS="${B13_VJS:-1}" B13_TABLE="${B13_TABLE:-1}"
export B13_TABLE_ARMS="${B13_TABLE_ARMS:-baseline,base,videorepa,${B13_ARM},aprx_vjs_loss,vjs_rw,vjs_rw_contrastive,vjs_draft}"
export B13_TABLE_REFS="${B13_TABLE_REFS:-videorepa,${B13_ARM},base,baseline}"
# B14 (motion loss LoRA; 몸통 shells/others/physical_aware/motion_loss_lora_body.sh). online = B2c 와 같은 학습 조건 (clip 8, 40 step, rank 16, lr 1e-4, batch 1, 256×448×17, seed 0),
#   평가 vp10 (VideoPhy 344 중 34 개마다 1) × seed 42. motion_loss_lora_improves_phys.sh 와 method 별 front-end (shells/online/exp_main/_rows/*/<method>_wan.sh) 가 같이 씀.
export B14_ARMS="${B14_ARMS:-pgml_loss,pgml_trans_loss,ours_trans_loss}"
export B14_CLIPS="${B14_CLIPS:-8}" B14_H="${B14_H:-256}" B14_W="${B14_W:-448}" B14_T="${B14_T:-17}"
export B14_STEPS="${B14_STEPS:-40}" B14_BATCH="${B14_BATCH:-1}" B14_RANK="${B14_RANK:-16}" B14_LR="${B14_LR:-1e-4}" B14_SEED="${B14_SEED:-0}"
export B14_LAMBDA_MODE="${B14_LAMBDA_MODE:-sched}" B14_LAMBDA0="${B14_LAMBDA0:-0.1}" B14_GATE="${B14_GATE:-d}"
export B14_PROMPTS="${B14_PROMPTS:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd -P)/examples/assets/physical_aware/videophy_vp10.txt}" B14_PROMPT_SET="${B14_PROMPT_SET:-vp10}"   # = 옛 B2c_vp10/record/prompts_vp10.txt (같은 sha256)
export B14_EVAL_SEEDS="${B14_EVAL_SEEDS:-1}" B14_EVAL_SEED0="${B14_EVAL_SEED0:-42}"
export B14_GEN_H="${B14_GEN_H:-256}" B14_GEN_W="${B14_GEN_W:-448}" B14_GEN_T="${B14_GEN_T:-17}" B14_NFE="${B14_NFE:-20}" B14_GEN_BATCH="${B14_GEN_BATCH:-2}"
export B14_VP_BATCH="${B14_VP_BATCH:-4}" B14_VP2="${B14_VP2:-1}" B14_TABLE_TAG="${B14_TABLE_TAG:-main}"
# VJS triplet 선호 학습 (vjs_triplet_*; A6000 48 GB 한 장). 몸통 shells/others/physical_aware/vjs_triplet_pref_body.sh.
#   2026-11-25 사용자 지시: main table 과 같은 480×832×97 NFE 50, cpu_offload 끔 (생성·평가·학습; OOM 이면 켜지 말고 멈춤).
#   (2026-11-24 의 256×448×17 NFE 20 run 은 07:57 KST 에 멈춤, 출력은 DB 이름·key 가 달라 그대로 둠)
#   DB: OpenVid 물리 사건 prompt 100 × seed 4 = 400 영상, 정확 VJS T 16 stride 6 center (main table B20·B24 fullcfg 와 같음).
#   학습 (Flow-DPO, b12_train): 200 step · batch 2 짝 · rank 16 · lr 5e-5 · β 5000 · seed 0 (480×832×97 batch 2 peak 35.4 GB·27 s/step 실측 2026-11-25).
#   평가 (사용자 2026-11-25 08:04 KST): VideoPhy 앞 100 prompt (vpfirst100) × seed 42, 학습과 같은 크기, VideoPhy SA·PC + VideoPhy-2 autorater + u_mag.
#   실측 (A6000, offload 끔): 생성 ≈ 165 s/영상, 정확 VJS T16 ≈ 235 s/영상.
export TP_N_PROMPTS="${TP_N_PROMPTS:-100}" TP_SEEDS="${TP_SEEDS:-4}" TP_SEED0="${TP_SEED0:-0}" TP_H="${TP_H:-480}" TP_W="${TP_W:-832}" TP_T="${TP_T:-97}" TP_NFE="${TP_NFE:-50}"
export TP_JT="${TP_JT:-16}" TP_JS="${TP_JS:-6}" TP_VJS_SIGN="${TP_VJS_SIGN:-1}" TP_SMALL_FRAC="${TP_SMALL_FRAC:-0.5}" TP_RAND_SEED="${TP_RAND_SEED:-0}" TP_MAX_JACCARD="${TP_MAX_JACCARD:-0.5}"
export TP_STEPS="${TP_STEPS:-200}" TP_BATCH="${TP_BATCH:-2}" TP_RANK="${TP_RANK:-16}" TP_LR="${TP_LR:-5e-5}" TP_SEED="${TP_SEED:-0}" TP_BETA="${TP_BETA:-5000}"
export TP_EVAL_SET="${TP_EVAL_SET:-vpfirst100}" TP_EVAL_SEED="${TP_EVAL_SEED:-42}" TP_EVAL_SEEDS="${TP_EVAL_SEEDS:-1}"
export TP_GEN_H="${TP_GEN_H:-${TP_H}}" TP_GEN_W="${TP_GEN_W:-${TP_W}}" TP_GEN_T="${TP_GEN_T:-${TP_T}}" TP_GEN_BATCH="${TP_GEN_BATCH:-1}" TP_CPU_OFFLOAD="${TP_CPU_OFFLOAD:-0}"
export TP_JBATCH="${TP_JBATCH:-2}" TP_VP_BATCH="${TP_VP_BATCH:-4}" TP_MET_BATCH="${TP_MET_BATCH:-4}" TP_VP2="${TP_VP2:-1}" TP_IDLE_CHECKS="${TP_IDLE_CHECKS:-5}"
# GRPO (vjs_triplet_grpo; 준비만 — 실행은 사용자 결정 뒤 TP_GRPO_RUN=1): group 4 · rollout NFE 10 (SDE, noise 0.7) · KL 0.004 · clip 1e-4 · lr 1e-4 · 1 epoch
export TP_G="${TP_G:-4}" TP_G_NFE="${TP_G_NFE:-10}" TP_G_KL="${TP_G_KL:-0.004}" TP_G_CLIP="${TP_G_CLIP:-1e-4}" TP_G_LR="${TP_G_LR:-1e-4}" TP_G_EPOCHS="${TP_G_EPOCHS:-1}"
export TP_G_NOISE="${TP_G_NOISE:-0.7}" TP_G_ITERS="${TP_G_ITERS:-0}"
# 실영상 (SSv2) triplet DB·DPO (2026-11-25): template 100 × 실영상 4, 정확 VJS T16 4 fps, DPO 입력 = 480×832 (비율 유지 pad) × 49 frame (12 fps 원본)
export TR_CHUNKS="${TR_CHUNKS:-00 01 02 03 04 05 06 07 08 09 10 11 12 13 14 15 16 17 18 19}" TR_N="${TR_N:-100}" TR_K="${TR_K:-4}" TR_MIN_FRAMES="${TR_MIN_FRAMES:-49}"
export TR_JT="${TR_JT:-16}" TR_FPS="${TR_FPS:-4}" TR_H="${TR_H:-480}" TR_W="${TR_W:-832}" TR_T="${TR_T:-49}" TR_ENC_BATCH="${TR_ENC_BATCH:-1}"
# offline 그룹 상대 학습 (실영상 DB 로 "GRPO", 2026-11-25): loss adv (A_i·(r_i − r̄) 의 −logσ) · step 당 그룹 1 (= 4 영상; DPO batch 2 짝과 같은 latent 수)
export TP_GR_LOSS="${TP_GR_LOSS:-adv}" TP_GR_GPS="${TP_GR_GPS:-1}"
