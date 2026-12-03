#!/bin/bash
# full VJS 의 입력 gradient 를 가볍게 근사해도 정확 gradient 와 같은 쪽인가 — VRAM·시간 대 방향 (사용자 2026-11-24, backward 근사 찾기)
# =====================================================================================================
# 실험 목표: full VJS 를 video diffusion latent 에 흘릴 때 OOM 이 나지 않도록, 정보 (gradient 방향) 를 잃지 않으면서 VRAM 을 줄이는 근사를 찾는다.
# 기준:     정확 gradient ∂VJS/∂x (x = V-JEPA 2 정규화 입력; envelope: G = P (J Jᵀ)⁺ J 고정, K=1024 행을 하나씩 2 차 미분)
#           마지막 LayerNorm 의 구조적 영방향 (n ∝ 1/γ) 은 지움 (null_proj 1; 2026-11-24 Codex r4: 지우지 않으면 float32 잡음 σ≈1e-5 가 1/σ² 가중으로 gradient 를 덮음).
#           결론 범위: V-JEPA 입력 x 공간의 방향·VRAM (latent 까지의 VAE VJP·전체 생성 파이프라인 VRAM 은 재지 않음).
# 후보 (서베이 thread M0–M2): rsvd_k<k> (M1, aprx_vjs_loss 의 rSVD top-k 부분합 gradient, p 2 q 1) · fwd_n<n> (M0 forward gradient, 방향 미분은 oracle → cos 만)
#           · hcg_m<m> (M2 Hutchinson probe m 개 + CG 50 회, λ = eps²) · mfree (방법 1: J 를 GPU 에 두지 않는 정확 gradient) · eig_n<n> (방법 2: 고유 항 n 개 표본)
#           기본 목록에서 hcg_m 은 뺌 (CG 의 A 에서 영방향을 지우지 않아 1 차에서 발산; 필요하면 GB_METHODS 에 더함, Codex r5).
#           방법을 더하면 같은 명령으로 이어 감 (끝난 (영상, 방법) 은 건너뜀; 단 bench code 가 바뀌면 condition 의 code 지문이 달라 멈춤 → record 를 옮기고 다시)
# 방법:     Wan2.2 생성 영상 GB_N 개 (B24 후보 0, VideoPhy vp10 prompt 0·3·6·9 의 slot seed 0; prompt 여럿, Codex r1) —> 영상마다 정확 gradient 저장
#           —> 후보마다 cos(g, g*) · ‖g‖/‖g*‖ · peak VRAM · 시간 (같은 영상의 정확 대비 비율)
# 판정 기준 (미리 정함): 후보마다 cos 평균 ≥ 0.9 이고 peak VRAM ≤ 0.5 × 정확 이면 '쓸 만함' (표에서 사용자가 판단; 자동 판정 없음)
# 결과:     workdir/_analysis/physical_aware/aprx_vjs_grad_matches_exact_grad/{eval/grad_bench.{csv,json}, record/{rows.jsonl, ref_grad/}}
# Run:      GPU=2 bash shells/online/exp_add/vjs_phy/aprx_vjs_grad_matches_exact_grad.sh   Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   GPU N 장: GPU=2,3 NUM_GPUS=2 …   (끊기면 같은 명령)
# Batch:    영상마다 Jacobian 행을 GB/LG_JAC_CHUNK 개씩, 2 차 미분 항을 GB/LG_REF_CHUNK 개씩 묶어 계산 (is_grads_batched; 영상끼리는 J 가 달라 하나씩).
#           진행은 tqdm (stderr·로그, TQDM_MININTERVAL 초마다, 기본 30), 끊기면 같은 명령으로 이어서 (끝난 (영상, 방법) 은 rows.jsonl 로 건너뜀).
# Env:      A6000 48 GB, conda env vd. T=8 에서 J 6 GiB, 정확 gradient = forward+2 차 미분 1,024 번 (영상당 수십 분 추정, 실측 아님).
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-VJS gradient 근사 대 정확}"; TODO_TITLE="full VJS 입력 gradient: 근사 방법의 방향 (cos) · VRAM · 시간 대 정확 gradient"
TODO_CRITERION="표로 판단: cos 평균 ≥ 0.9 이고 peak VRAM ≤ 0.5 × 정확"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[grad_bench] GPU=<번호 목록> 을 주세요 (예 GPU=2 또는 GPU=2,3)" >&2; exit 2; }
export NUM_GPUS="${NUM_GPUS:-1}"   # --num_gpus N (사용자 규칙 11-27): GPU 목록의 앞 N 장, 영상 k → GPU k % N, 결과는 N 과 무관
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU//,/_}.lock}"   # (아래 python 이 GPU 마다 lock 을 잡으므로 stage flock 은 끔)
case "$(realpath -m "${GPU_LOCK:-${ROOT}/workdir/x}")" in "$(realpath -m "${ROOT}/workdir")"/*) ;; *) echo "[grad_bench] GPU_LOCK 은 workdir 안에만: ${GPU_LOCK}" >&2; exit 2;; esac   # Codex 11-27 r1
export WD_TOPIC=physical_aware; unset TODO_RUN_DIR TODO_LEGACY_ROOT
export GB_GPU_LOCK_DIR="${GB_GPU_LOCK_DIR-$(dirname "${GPU_LOCK:-${ROOT}/workdir/online/_locks/x}")}"; export GPU_LOCK=""   # GPU 마다 a6000_gpu<n>.lock (Codex 11-27 r3)                                                    # 물려받은 결과 폴더를 쓰지 않음
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export GB_VIDEOS_DIR="${GB_VIDEOS_DIR:-${ROOT}/workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_data/physical_aware/bon_cands/vp10_seed0x4_480x832x97_ncand4_stride1000/cand/c0/videos}"
export GB_PATTERN="${GB_PATTERN:-p0[0369]_s0.mp4}"
export GB_N="${GB_N:-4}" GB_T="${GB_T:-8}" GB_STRIDE="${GB_STRIDE:-6}" GB_METHODS="${GB_METHODS:-exact,mfree,eig_n64,eig_n256,rsvd_k8,rsvd_k32,rsvd_k128,rsvd_k256,rsvd_k512,fwd_n64}"
export GB_JAC_CHUNK="${GB_JAC_CHUNK:-8}" GB_REF_CHUNK="${GB_REF_CHUNK:-1}" GB_P="${GB_P:-2}" GB_Q="${GB_Q:-1}" GB_SEED="${GB_SEED:-0}" GB_HCG_ITERS="${GB_HCG_ITERS:-50}" GB_HCG_DAMP="${GB_HCG_DAMP:-1e-12}"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then
  L="$(wd_analysis "${TODO_ID}")/record/log/${TODO_ID}.log" || exit 2
  detach_if_requested "${TODO_ID}" "${L}" "$@"
fi
source "$(wd_shell common/physical_aware/vjs_grad_bench_body.sh)" || exit 2
