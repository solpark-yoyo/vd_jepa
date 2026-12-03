#!/bin/bash
# x_t (video latent) 까지 흘린 aprx VJS loss 의 gradient 가 정확값과 같은 쪽이며 VRAM 이 줄어드는가 (사용자 2026-11-24: x_t → x_{0|t} → loss = aprx_VJS → x_t)
# =====================================================================================================
# 실험 목표: diffusion latent x_t 에 VJS loss gradient 를 흘릴 때, 정보 (방향) 를 잃지 않으면서 OOM 없이 되는 근사를 고른다.
# 사슬:     x0 (Wan2.2 생성, CFG) → x_t = (1−σ)x0 + σε → v = transformer(x_t) (cond 만) → x̂0 = x_t − σv → VAE decode → V-JEPA 2 → loss = VJS (방법)
#           → ∂loss/∂x_t (transformer 를 거슬러). 계산은 ① x̂0 (no_grad) ② ∂loss/∂x̂0 ③ transformer 재계산 + backward (같은 값, 메모리 절약 순서).
# 후보:     exact (기준; ② 동안 transformer 를 CPU 로 = offload, 정확값용) · mfree (J 를 GPU 에 두지 않는 정확값) · eig_n<n> · rsvd_k<k>
#           exact·mfree·eig 는 LayerNorm 영방향 제거한 VJS. rsvd_k 는 top-k 부분합이라 영방향 (가장 작은 σ) 을 쓰지 않음 (투영 없음, Codex r2).
#           VAE 는 전체를 미분 (--vae_vjp full, causal cache 경로 포함; Codex r1). rsvd_k 는 기존 jepa_grad 그대로 (power iteration 의 Jv 가 float32 고정
#           eps_fd 차분이라 작은 방향에서 부정확할 수 있음 — 기존 aprx_vjs_loss 를 그대로 재는 것이 목적, Codex 지적은 결과 해석에 적음).
#           <방법>@frame = 그 방법을 latent frame 별 VAE VJP (aprx_vjs_loss·vjs_guidance 의 cache 끊긴 근사) 로 — VAE 근사의 영향도 따로 봄 (Codex r3).
#           frame 은 aprx_vjs_loss 와 같은 aux.frame_index (T17·8·2 → 0,2,4,6,9,11,13,15).
#           peak = 단계 (① x̂0, ② VJS+VAE VJP, ③ transformer backward) 마다 max_memory_allocated 의 최댓값 (reserved 도 기록).
# 판정 기준 (미리 정함, 표로 사용자가): cos_xt 평균 ≥ 0.9 이고 peak_reserved_mib_max (+ CUDA context ≈ 0.5 GB) 가 A6000 48 GB 안 (offload 없이) 이면 '쓸 만함'.
# 결과:     workdir/_analysis/physical_aware/aprx_vjs_latent_grad_matches_exact/{eval/latent_grad_bench.{csv,json}, record/{rows.jsonl, ref/}}
# Run:      GPU=2 bash shells/online/exp_add/vjs_phy/aprx_vjs_latent_grad_matches_exact.sh   Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   GPU N 장: GPU=2,3 NUM_GPUS=2 …   (끊기면 같은 명령)
# Batch:    영상마다 Jacobian 행을 GB/LG_JAC_CHUNK 개씩, 2 차 미분 항을 GB/LG_REF_CHUNK 개씩 묶어 계산 (is_grads_batched; 영상끼리는 J 가 달라 하나씩).
#           진행은 tqdm (stderr·로그, TQDM_MININTERVAL 초마다, 기본 30), 끊기면 같은 명령으로 이어서 (끝난 (영상, 방법) 은 rows.jsonl 로 건너뜀).
# Env:      A6000 48 GB, conda env vd. online 크기 256×448×17 (latent 5×16×28), NFE 20, VJS T8 stride 2. (영상 4 × σ 3) × 방법 (exact·mfree 각 ≈ 7 분) ≈ 3 h 추정.
# =====================================================================================================
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_exp.sh" || exit 2
TODO_NAME="${TODO_NAME:-latent VJS gradient 근사 대 정확}"; TODO_TITLE="x_t 까지 흘린 VJS loss gradient: 근사 방법의 방향 (cos) · 전체 peak VRAM · 시간 대 정확"
TODO_CRITERION="표로 판단: cos_xt 평균 ≥ 0.9 이고 offload 없이 peak ≤ 48 GB"
GPU="${GPU:-${CUDA_VISIBLE_DEVICES:-}}"; [[ "${GPU}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[latent_bench] GPU=<번호 목록> 을 주세요 (예 GPU=2 또는 GPU=2,3)" >&2; exit 2; }
export NUM_GPUS="${NUM_GPUS:-1}"   # --num_gpus N (사용자 규칙 11-27): GPU 목록의 앞 N 장, 영상 k → GPU k % N, 결과는 N 과 무관
export CUDA_VISIBLE_DEVICES="${GPU}" GPU_WAIT="${GPU_WAIT:-0}" YIELD_GPU="${YIELD_GPU:-0}"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_common.sh" || exit 2
export GPU_LOCK="${GPU_LOCK-${ROOT}/workdir/online/_locks/a6000_gpu${GPU//,/_}.lock}"   # (아래 python 이 GPU 마다 lock 을 잡으므로 stage flock 은 끔)
case "$(realpath -m "${GPU_LOCK:-${ROOT}/workdir/x}")" in "$(realpath -m "${ROOT}/workdir")"/*) ;; *) echo "[latent_bench] GPU_LOCK 은 workdir 안에만: ${GPU_LOCK}" >&2; exit 2;; esac   # Codex r2
export WD_TOPIC=physical_aware; unset TODO_RUN_DIR TODO_LEGACY_ROOT
export GB_GPU_LOCK_DIR="${GB_GPU_LOCK_DIR-$(dirname "${GPU_LOCK:-${ROOT}/workdir/online/_locks/x}")}"; export GPU_LOCK=""   # GPU 마다 a6000_gpu<n>.lock (Codex 11-27 r3)                                                    # 물려받은 결과 폴더를 쓰지 않음 (Codex r2)
source "$(dirname "${BASH_SOURCE[0]}")/../../physical_aware/_cfg.sh"
source "$(dirname "${BASH_SOURCE[0]}")/../../../others/_paths.sh"
export LG_PROMPTS="${LG_PROMPTS:-${ROOT}/examples/assets/physical_aware/prompts_vp10.txt}" LG_PROMPT_IDS="${LG_PROMPT_IDS:-0,3,6,9}" LG_SEED="${LG_SEED:-0}"
export LG_H="${LG_H:-256}" LG_W="${LG_W:-448}" LG_T="${LG_T:-17}" LG_NFE="${LG_NFE:-20}" LG_GUIDANCE="${LG_GUIDANCE:-5.0}" LG_SIGMAS="${LG_SIGMAS:-0.8,0.5,0.2}"
export LG_METHODS="${LG_METHODS:-exact,mfree,mfree@frame,eig_n256,rsvd_k32,rsvd_k128,rsvd_k256,rsvd_k256@frame}" LG_JT="${LG_JT:-8}" LG_JSTRIDE="${LG_JSTRIDE:-2}"
export LG_VAE_VJP="${LG_VAE_VJP:-full}" LG_JAC_CHUNK="${LG_JAC_CHUNK:-8}" LG_REF_CHUNK="${LG_REF_CHUNK:-1}" LG_P="${LG_P:-2}" LG_Q="${LG_Q:-1}" LG_EXACT_OFFLOAD="${LG_EXACT_OFFLOAD:-1}"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then
  L="$(wd_analysis "${TODO_ID}")/record/log/${TODO_ID}.log" || exit 2
  detach_if_requested "${TODO_ID}" "${L}" "$@"
fi
source "$(wd_shell common/physical_aware/vjs_latent_grad_bench_body.sh)" || exit 2
