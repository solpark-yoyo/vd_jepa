#!/bin/bash
# MOTIVE (motion attribution data 선택) 재구현 + VoE surprise 선택 비교 몸통 — 입구 shells/{online,offline}/exp_main/data_curation/{baselines,ours}/<arm>.sh 가 부름 (2026-11-29)
# =====================================================================================================
# Exp:       Wan2.2-TI2V-5B 를 OpenVid pool 에서 고른 10% 로 fine-tune 했을 때, (a) MOTIVE (motion-mask 가중 flow-matching loss 의 gradient → Fastfood 512
#            투영 → query 와 cos → query 마다 90 percentile 넘는 표 수로 top-K; Wu et al., arXiv 2601.08828; 설계 research_log/motive_261129/DESIGN.md) 와
#            (b) ours = V-JEPA 2 predictor VoE surprise 가 가장 낮은 K 개 로 고른 data 가 base·무작위·motion 크기보다 물리 타당성을 더 올리는가
#            (전체 FT 와는 참고 비교만).
# 목적:      arm = base (FT 없음) | full_ft (pool 전부) | random | motion_magnitude (flow 크기 상위) | motive_wo_motion_mask (mask 없는 L) | motive |
#            vjepa_feat (V-JEPA embedding 의 query 유사도, MOTIVE Table 1 baseline) | wmreward (WMReward surprise 낮은 순; 2026-11-30 추가) |
#            voe_surprise (ours). FT arm 은 모두 같은 pool (latents valid 뒤 목록)·같은 K = round(FRAC·N)·같은 FT 설정·step 수·FT seed (SEEDS)·같은 eval
#            prompt·gen seed (full_ft 만 data 가 pool 전부라 epoch 당 step 이 다름 — 예외로 기록). arm·seed 마다 FT → 생성 → VideoPhy·VideoPhy-2 (같은 영상을
#            두 평가기로) · VBench Dynamic degree → 표 (_tables/…/table.md 주 표, aux_table.md 보조, compare_voe_surprise_vs_motive.md 판정).
# 판정 기준: 주 표 = VideoPhy SA·PC (≥0.5 비율), VideoPhy-2 SA·PC (≥4 비율), 영상 단위 bootstrap 95% CI (FT seed 평균 뒤).
#            (1) 결합 판정 (compare.md 첫머리; table.py 가 그대로 계산): voe_surprise·motive 각각, VideoPhy-2 PC≥4 의 짝 차이 (arm − 비교 arm) 95% CI
#                하한이 base·random·motion_magnitude **모두** 에 대해 > 0 → "예", 하나라도 상한 < 0 → "아니오", 그 밖 → "확인하지 못함" (arm 이 빠지면 보류).
#                full_ft (pool 전부) 는 비교 줄만 (대가가 있다 / 근거 없음 / 더 좋다) — 비열등성 검정 (허용 한계) 은 하지 않음.
#            K = round(FRAC·N_valid) (latents valid 뒤 pool 수 기준; pool_valid < POOL_N 이면 경고하고 lists/valid_check.json 에 기록, query 유형별 수가
#                줄면 멈춤 — ALLOW_QUERY_LOSS=1 이면 경고만, select 에도 넘김).
#            CI: FT seed 1 개 = 영상 bootstrap (seed 변동은 반영 안 됨, 조건부 결과로 표 아래에 적음), 여러 개 = seed × 영상 2 단계 bootstrap.
#            남은 문제 (Codex r4): lists.py 가 eligible_sha256 을 아직 기록하지 않아 run_check 는 적격 집합이 바뀌어도 경고만 (part C 에 요청).
#            남은 문제 (Codex r1 newarms, 고치지 않고 기록 2026-12-01):
#              (a) 선택 구간 ≠ 학습 구간: VoE·V-JEPA feat·WMReward 점수는 원본 clip 의 가운데 4 초, FT latent·MOTIVE gradient·flow 는 clip 시작부터
#                  81 frame (16 fps, 5.06 초) → 선택에 쓴 구간과 학습한 구간이 다를 수 있음 (voe_surprise arm 은 이미 이 조건으로 실행됨).
#              (b) DKEY 에 OPENVID_ROOT·적격 집합 지문이 없음 (같은 csv·규모의 다른 영상 폴더가 같은 출력 폴더를 씀; run_check 가 lists.json 과 대조만).
#              (c) 기본 query 는 caption keyword 로 고른 미검수 clip (QUERY_FIXED 권장, 필수화는 안 함).
#              (d) N>1 FT 는 all-reduce 합산 순서로 bf16 수치 차이가 있을 수 있음 (본 실행 N=1).
#            online 기본 (CONFIG 없음) 의 min_seconds = max(T/FPS, 4.0) (가운데 4 초 점수용); T/FPS 보다 크면 data key 에 /min=<값>.
#            (2) motion mask 기여 = motive − motive_wo_motion_mask 의 PC≥4 CI. (3) ours: compare_voe_surprise_vs_motive 의 PC≥4 판정 한 줄
#                (VoE 가 더 높음 / MOTIVE 가 더 높음 / 유의한 차이를 확인하지 못함) + Dynamic degree 보조 줄 (움직임을 줄여 물리가 좋아 보이는지).
#            판정 출력: offline·online CONFIG=a6000_12h = 판정 줄 출력, online (CONFIG 없음, 작은 기능 확인) = 숫자만 ("기능 확인, 판정 없음"; VERDICT=0).
#            query 주의 (Codex r3): 기본 query 는 OpenVid caption keyword 로 고른 실제 clip (논문 query = Veo-3 생성, 공개 안 됨) — 영상으로 motion
#                유형을 검수하지 않았음. 판정용 실행은 queries_review.md 를 보고 QUERY_FIXED=<검수 csv> 를 주는 것을 권함 (아니면 보고에 적을 것).
# 선행:      ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers, ckpt/original_ckpt/flow/alltracker/alltracker.pth (flow), evaluator/phyeval/{videocon_physics,
#            videophy_2_auto}, evaluator/vbench/raft/models/raft-things.pth, V-JEPA 2 (WMReward 공식 가중치; vjepa_proxy.extract), datasets/openvid.
# Run:       입구 shell 로 (ARM 을 정함): GPU=2 bash shells/online/exp_main/data_curation/ours/motive.sh   (끊기면 같은 명령으로 이어서)
#            Dry-run: DRY_RUN=1 …   Detach: DETACH=1 …   단계만: STAGES="gen eval dd" …   여러 arm: ARMS="base random motive" …
#            표: bash shells/<mode>/exp_main/data_curation/make_table.sh.  단계: lists latents valid flow grads voe wmr vjq select db ft gen eval dd [pgb] table
#            (wmr = WMReward surprise (wmreward_pool, pool_valid), vjq = query 의 V-JEPA 원자료 (vjepa_proxy.extract, queries_valid) — 2026-11-30)
#            (pgb = PhyGenBench 오픈 경로, 기본 단계 밖·보조; 표에 넣으려면 TABLE_PGB=1).
# Env:       MOTIVE_MODE=online|offline (입구가 정함).
#            online CONFIG=a6000_12h (실행용, 2026-11-29 시간 재기: 352×640×81 이 base 영상이 깨지지 않는 최소 해상도, 256×448 은 깨짐):
#                      352×640×81 fps 16 (학습·평가 같음), NFE 50, LoRA rank 16 lr 1e-5 (A6000 48 GB 는 5B full FT 불가 → LoRA; 논문의 full FT 와 다름),
#                      POOL_N 1000, query 10 type × 5, EVAL_SET vpfirst50, REPEAT 5, GB 1, MAX_STEPS 0, GPU=2 NUM_GPUS=1, SEEDS "0"; data key 앞에 cfg=a6000_12h.
#                      판정 줄 출력 (VERDICT=1). OPENVID_ROOT 기본 datasets/openvid/train_64k (1600 clip) 로는 10 type × 5 query 가 모자랄 수 있음
#                      (lists 가 멈춤; 더 큰 OPENVID_ROOT 또는 ALLOW_SHORT=1 / QUERY_FIXED=<검수 csv>).
#            online (CONFIG 없음) = A6000 48 GB 기능 확인 (판정 줄 없음, VERDICT=0): GPU=2|3|2,3 (이 서버는 GPU 2·3 만; NUM_GPUS ≤ GPU 수), YIELD_GPU=0 GPU_WAIT=0, GPU 마다 lock
#                      workdir/online/_locks/a6000_gpu<n>.lock (SHARE_GPU_LOCK=1 이면 lock 없이 공유 실행), ft=lora, SEEDS="0".
#                      online 은 MAX_STEPS=20·GB=1 로 step 수를 모든 arm 에 같게 자름 → full_ft (pool 40) 는 pool 의 일부만 봄 (기능 확인이라 그대로).
#            offline = H100×4 (GPUS=0,1,2,3, NUM_GPUS=4), SEEDS="0 1 2". SCALE=p1k (기본: pool 1000 → arm 마다 100 clip, query 10 type × 5,
#                      480×832×81, eval vpfirst100 + 같은 영상의 VideoPhy-2, gen seed 1, full_ft = pool 1000) | paper (pool 10000, eval vpfirst50).
#                      FT = full, lr 1e-5, rep 50, gb 4 (요약본 기준, 확인 안 됨).
#            SMOKE=1 → workdir/<mode>/exp_smoke/ (_paths.sh 의 WD_EXP). 크기·설정: POOL_N Q_TYPES Q_PER_TYPE H W T FPS FRAC REPEAT GB MAX_STEPS LR FT_MODE
#            RANK SEEDS EVAL_SET EVAL_SEED EVAL_H EVAL_W EVAL_T EVAL_NFE BATCH VOE_BATCH NUM_GPUS FLOW_MODE MOT_REDUCE OPENVID_CSV OPENVID_ROOT N_BOOT PGB_N
#            QUERY_FIXED ALLOW_SHORT VERDICT.
#            *_ftwin arm (2026-12-02): voe_ftwin·wmreward_ftwin·vjepa_feat_ftwin = 점수를 clip 가운데 4 초가 아니라 FT 가 쓰는 처음 81/16 초에서 잼 (선택 규칙·FT·eval 은
#                      원래 arm 과 같음). 단계 ftwin (CPU) → voe_ft → wmr_ft → select …; 기본 STAGES 에는 없음 (STAGES 로 줌). T=81 FPS=16 만.
#                      표에서는 최고 표시 묶음 밖 (참고) 이라 기존 행의 <sup>*</sup> 가 바뀌지 않음.
#            CONFIG=official (2026-12-02): Wan2.2 TI2V 공식 생성 크기 704×1280×121 24 fps NFE 50 guidance 5.0, FT 는 LoRA r16 lr 1e-5 rep 5 (a6000_12h 와 같음), min_seconds 5.0625.
#            SEL_FROM=352x640 (official 만): a6000_12h 에서 만든 선택을 읽기 전용으로 복사 (sel_import; 새 폴더 key sel=352x640/) → 선택 합집합 clip 만 latent → FT·생성·채점.
#                      lists·valid·flow·grads·score 단계는 쓰지 않음 (full_ft 도 제외). motive·motion_mag 의 선택은 352×640 에서 잰 것이라 표 아래에 적음.
#            CPU_OFFLOAD (0|1, 기본 0)·GEN_BATCH (기본 1; 같은 seed 라도 batch 가 다르면 영상이 다름 → 1 이 아니면 설정 폴더 이름 끝에 _gb<N>)·GRAD_PROJ_CACHE_GB (official 기본 8)·MIN_SECONDS.
#            SEL_SEED (random arm 의 선택 seed; 기본 = FT seed 와 같음): SEL_SEED=0 SEEDS="1 2" → random 은 seed 0 의 clip 묶음을 그대로 쓰고 FT seed 만 바뀜
#                      (다른 arm 의 선택은 결정적이라 영향 없음). 폴더 key 는 그대로라 같은 폴더에 다른 선택 seed 의 selection 이 있으면 select·ft·table 이 멈춤.
#                      선택을 고정하므로 random 을 다시 뽑을 때의 변동은 이 실험으로 알 수 없음. PAIRS=random:motive → 표에 seed_table·compare_random_vs_motive 추가.
#            FLOW_MODE: pair (기본, Codex r2; 결정 2026-11-29 유지) = 이웃 frame 사이 flow — 논문 §2.1 은 frame 간 optical flow 로 mask 를 정의함.
#                      §3.4·식 12 는 영상 전체의 AllTracker 출력 (frame 0 기준 dense track) 에서 변위를 취한다고 읽을 수도 있음 (Codex r3 반론) →
#                      track0 (frame 0 → f 누적 변위) 도 선택지 (결과 폴더 mask=<mode> 가 다름; 두 해석은 별도 실험으로 보고) | delta.
#            T_FIX: 751 (기본; 결정 2026-11-29 유지 — 지시서 값). Codex r3 반론: 논문 Appendix F.1 은 denoising trajectory 의 가운데 시점 →
#                      T_FIX=mid (Wan2.2 UniPC shift 5·50 step 가운데 = 833; grads 폴더 t=mid) 를 별도 실험으로.
#            GRAD_PROJ_CACHE_GB (grads --proj_cache_gb; a6000_12h 기본 20: 8.2 s/clip·peak 40.7 GB, 없으면 12 s·20.7 GB), T_FIX (751 기본 | mid = 833).
#            VideoPhy-2 파싱 실패 (점수 0) 는 eval 단계가 utils_local.motive.vp2_retry 로 실패 영상만 다시 평가 (VP2_RETRY 번, 기본 2); 그래도 남으면 표가 멈춤.
#            EVAL_FOLLOW=1: STAGES=gen 과 STAGES="eval dd" 를 다른 process 로 동시에 — eval 쪽은 생성이 끝난 arm·seed (captions.csv + 영상 전부) 부터
#                      처리하고 남은 것은 EVAL_FOLLOW_SEC (기본 300 초) 마다 다시 봄 (EVAL_FOLLOW_MAX_H 시간 넘으면 exit 3). 두 process 는 SHARE_GPU_LOCK=1.
#            입구 인자: --num_gpus N (= NUM_GPUS), 그 밖의 인자는 거부.
#            동시 실행 (GPU 한 장, a6000_12h): lists 뒤 STAGES="latents valid" · STAGES=flow · STAGES=voe 를 서로 다른 process 로 (SHARE_GPU_LOCK=1)
#                      돌려도 쓰는 파일이 겹치지 않음 (latents/·lists/*_valid.csv · flow/<mode>/ · voe/vjepa_raw_v2/ · log 는 단계 묶음마다).
#                      flow·voe 는 lists 출력 pool.csv·queries.csv 로 돌고, select·grads·db 는 *_valid.csv 의 clip 만 봄 (빠진 clip 의 flow·voe 는 무시).
#            FT 결정성: 본 실행은 GPU 1 장 (N=1). N>1 (torch.distributed) 은 같은 sample·순서지만 all-reduce 합산 순서에 따라 bf16 수치 차이만
#                      있을 수 있음 (part C 의 N=1 vs 2 CPU 시험 차이 1e-6).
# 출력:      workdir/<mode>/<exp_main|exp_smoke>/Wan2.2-TI2V-5B-Diffusers/motive/
#              _data/<data key>/record/{lists (pool·queries + *_valid.csv), latents, flow/<flow_mode>, grads/mask=<m>/red=<r>/t=751/proj=512/{pool,query},
#                                        voe/vjepa_raw_v2, db_compare/<hash>}   (arm 들이 함께 씀)
#              <arm>/<data key>/<arm k=v>/<ft k=v>/seed=S/{results/{ckpt,<setting>},eval/{videophy,videophy2,dynamic_degree}/<setting>,record/{selection,train,<setting>}}
#              base/{results,eval,record}/<setting>,  _tables/<setting>/<arms>_<hash>/
#            data key = data=openvid-<csv sha 앞 8>/pool=<N>/q=<type 수>x<Q_PER_TYPE>-<type 목록 hash 8>/res=<H>x<W>x<T>/fps=<FPS> (규모·query·dataset 이 다르면 다른 폴더;
#            lists 뒤 단계는 lists.json 의 설정이 지금과 같은지 확인). setting = vpfirst<N>_seed<S>_<H>x<W>x<T>_fps<FPS>_nfe<NFE>.
# =====================================================================================================
set -o pipefail
source "$(dirname "${BASH_SOURCE[0]}")/../_common.sh" || exit 2
# 1. [Parser]
ORIG_ARGS=("$@")
while (( $# )); do   # 입구 shell 의 인자: --num_gpus N 만 (Codex r3; 모르는 인자는 거부)
  case "$1" in
    --num_gpus) [[ $# -ge 2 ]] || { echo "[motive] --num_gpus 다음에 값" >&2; exit 2; }; NUM_GPUS="$2"; shift 2 ;;
    --num_gpus=*) NUM_GPUS="${1#*=}"; shift ;;
    *) echo "[motive] 모르는 인자: $1 (입구 shell 은 --num_gpus N 만 받음; 나머지는 env)" >&2; exit 2 ;;
  esac
done
MOTIVE_MODE="${MOTIVE_MODE:-online}"; SCALE="${SCALE:-p1k}"; CONFIG="${CONFIG:-}"
P10=compress,bounce,roll,explode,float,free_fall,slide,spin,stretch,swing
[[ -z "${CONFIG}" || "${MOTIVE_MODE}:${CONFIG}" == online:a6000_12h || "${MOTIVE_MODE}:${CONFIG}" == online:official ]] || { echo "[motive] CONFIG 는 (online) a6000_12h|official 만: ${MOTIVE_MODE}:${CONFIG}" >&2; exit 2; }
CFGKEY="${CONFIG}"; [[ "${CONFIG}" == official ]] && CFGKEY=official_704x1280x121_24fps   # data key 의 cfg= 이름
case "${MOTIVE_MODE}:${CONFIG}" in
  online:)  D_POOL=40; D_TYPES=roll,spin; D_QPT=1; D_H=256; D_W=448; D_T=33; D_FT=lora; D_REP=1; D_GB=1; D_STEPS=20; D_EVAL=vpfirst2; D_NFE=20; D_NG=1
            D_ROOT=datasets/openvid/train_64k; D_SEEDS=0; D_PGB=2; D_VERDICT=0 ;;
  online:a6000_12h) D_POOL=1000; D_TYPES="${P10}"; D_QPT=5; D_H=352; D_W=640; D_T=81; D_FT=lora; D_REP=5; D_GB=1; D_STEPS=0; D_EVAL=vpfirst50; D_NFE=50
            D_NG=1; D_ROOT=datasets/openvid/train_64k; D_SEEDS=0; D_PGB=10; D_VERDICT=1; D_PCACHE=20 ;;
  online:official) D_POOL=1000; D_TYPES="${P10}"; D_QPT=5; D_H=704; D_W=1280; D_T=121; D_FPS=24; D_MINSEC=5.0625; D_FT=lora; D_REP=5; D_GB=1; D_STEPS=0; D_EVAL=vpfirst50
            D_NFE=50; D_NG=1; D_ROOT=datasets/openvid/train_64k; D_SEEDS=0; D_PGB=10; D_VERDICT=1; D_PCACHE=8 ;;   # Wan2.2 TI2V 공식 생성 크기 (guidance 5.0 = gen.py 기본)
esac
case "${MOTIVE_MODE}" in
  online) ;;
  offline) D_TYPES="${P10}"; D_QPT=5; D_VERDICT=1; D_H=480; D_W=832; D_T=81; D_FT=full
           D_REP=50; D_GB=4; D_STEPS=0; D_NFE=50; D_NG=4; D_ROOT=datasets/openvid/videos; D_SEEDS="0 1 2"; D_PGB=160
           case "${SCALE}" in
             p1k)   D_POOL=1000; D_EVAL=vpfirst100 ;;
             paper) D_POOL=10000; D_EVAL=vpfirst50 ;;
             *) echo "[motive] SCALE 는 p1k|paper: ${SCALE}" >&2; exit 2 ;;
           esac ;;
  *) echo "[motive] MOTIVE_MODE 는 online|offline: ${MOTIVE_MODE}" >&2; exit 2 ;;
esac
ARMS="${ARMS:-${ARM:-base}}"; [[ -n "${SEL_FROM:-}" ]] && STAGES="${STAGES:-select latents ft gen eval dd}"; STAGES="${STAGES:-lists latents valid flow grads voe wmr vjq select db ft gen eval dd}"
POOL_N="${POOL_N:-${D_POOL}}"; Q_TYPES="${Q_TYPES:-${D_TYPES}}"; Q_PER_TYPE="${Q_PER_TYPE:-${D_QPT}}"
H="${H:-${D_H}}"; W="${W:-${D_W}}"; T="${T:-${D_T}}"; FPS="${FPS:-${D_FPS:-16}}"; SEL_FROM="${SEL_FROM:-}"; CPU_OFFLOAD="${CPU_OFFLOAD:-0}"; GEN_BATCH="${GEN_BATCH:-1}"
[[ "${CONFIG}" != official || "${H}x${W}x${T}@${FPS}" == 704x1280x121@24 ]] || { echo "[motive] CONFIG=official 은 704×1280×121 24 fps 고정 (지금 ${H}x${W}x${T}@${FPS})" >&2; exit 2; }
[[ -z "${SEL_FROM}" || "${CONFIG}:${SEL_FROM}" == official:352x640 ]] || { echo "[motive] SEL_FROM 은 CONFIG=official 에서 352x640 만: '${CONFIG}:${SEL_FROM}'" >&2; exit 2; }
[[ "${CPU_OFFLOAD}" == 0 || "${CPU_OFFLOAD}" == 1 ]] || { echo "[motive] CPU_OFFLOAD 는 0|1" >&2; exit 2; }
FLOW_MODE="${FLOW_MODE:-pair}"; MOT_REDUCE="${MOT_REDUCE:-mean}"; T_FIX="${T_FIX:-751}"; PROJ="${PROJ:-512}"; TAU="${TAU:-90}"; FRAC="${FRAC:-0.1}"
FT_MODE="${FT_MODE:-${D_FT}}"; LR="${LR:-1e-5}"; REPEAT="${REPEAT:-${D_REP}}"; GB="${GB:-${D_GB}}"; MAX_STEPS="${MAX_STEPS:-${D_STEPS}}"; RANK="${RANK:-16}"
SEEDS="${SEEDS:-${SEED:-${D_SEEDS}}}"; SEL_SEED="${SEL_SEED:-}"; PAIRS="${PAIRS:-}"   # SEL_SEED = random arm 의 선택 seed (빈 값 = FT seed 와 같음), PAIRS = 표의 추가 짝 (예 random:motive)
[[ -z "${SEL_SEED}" || "${SEL_SEED}" =~ ^[0-9]+$ ]] || { echo "[motive] SEL_SEED 는 0 이상 정수: ${SEL_SEED}" >&2; exit 2; }
[[ -z "${PAIRS}" || "${PAIRS}" =~ ^[a-z_]+:[a-z_]+(,[a-z_]+:[a-z_]+)*$ ]] || { echo "[motive] PAIRS 는 A:B[,A:B]: ${PAIRS}" >&2; exit 2; }
EVAL_SET="${EVAL_SET:-${D_EVAL}}"; EVAL_SEED="${EVAL_SEED:-0}"; EVAL_H="${EVAL_H:-${H}}"; EVAL_W="${EVAL_W:-${W}}"; EVAL_T="${EVAL_T:-${T}}"; EVAL_NFE="${EVAL_NFE:-${D_NFE}}"
BATCH="${BATCH:-1}"; VOE_BATCH="${VOE_BATCH:-8}"; WMR_BATCH="${WMR_BATCH:-4}"; VP_BATCH="${VP_BATCH:-4}"; NUM_GPUS="${NUM_GPUS:-${D_NG}}"; N_BOOT="${N_BOOT:-10000}"; PGB_N="${PGB_N:-${D_PGB}}"
GRAD_PROJ_CACHE_GB="${GRAD_PROJ_CACHE_GB-${D_PCACHE:-}}"; GX=(); [[ -n "${GRAD_PROJ_CACHE_GB}" ]] && GX=(--proj_cache_gb "${GRAD_PROJ_CACHE_GB}")
EVAL_FOLLOW="${EVAL_FOLLOW:-0}"; EVAL_FOLLOW_SEC="${EVAL_FOLLOW_SEC:-300}"; EVAL_FOLLOW_MAX_H="${EVAL_FOLLOW_MAX_H:-72}"; VP2_RETRY="${VP2_RETRY:-2}"
[[ "${EVAL_FOLLOW}" == 0 || "${EVAL_FOLLOW}" == 1 ]] || { echo "[motive] EVAL_FOLLOW 는 0|1" >&2; exit 2; }
for v in EVAL_FOLLOW_SEC EVAL_FOLLOW_MAX_H VP2_RETRY; do [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "[motive] ${v} 는 0 이상 정수" >&2; exit 2; }; done
ALLOW_QUERY_LOSS="${ALLOW_QUERY_LOSS:-0}"; [[ "${ALLOW_QUERY_LOSS}" == 0 || "${ALLOW_QUERY_LOSS}" == 1 ]] || { echo "[motive] ALLOW_QUERY_LOSS 는 0|1" >&2; exit 2; }
TABLE_PGB="${TABLE_PGB:-0}"; VERDICT="${VERDICT:-${D_VERDICT}}"; QUERY_FIXED="${QUERY_FIXED:-}"; ALLOW_SHORT="${ALLOW_SHORT:-0}"
[[ "${VERDICT}" == 0 || "${VERDICT}" == 1 ]] || { echo "[motive] VERDICT 는 0|1" >&2; exit 2; }
[[ "${ALLOW_SHORT}" == 0 || "${ALLOW_SHORT}" == 1 ]] || { echo "[motive] ALLOW_SHORT 는 0|1" >&2; exit 2; }
ROOT="$(realpath "${ROOT}")" || exit 2; cd "${ROOT}" || exit 2
OPENVID_CSV="${OPENVID_CSV:-${ROOT}/datasets/openvid/OpenVid-1M.csv}"; OPENVID_ROOT="${OPENVID_ROOT:-${ROOT}/${D_ROOT}}"
export PYTHONDONTWRITEBYTECODE=1; unset SHARD_ID NUM_SHARDS
for v in GEN_BATCH POOL_N Q_PER_TYPE H W T FPS REPEAT GB RANK BATCH VOE_BATCH WMR_BATCH VP_BATCH NUM_GPUS EVAL_H EVAL_W EVAL_T EVAL_NFE N_BOOT PGB_N; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "[motive] ${v} 는 양의 정수: ${!v}" >&2; exit 2; }; done
[[ "${T_FIX}" == mid || "${T_FIX}" =~ ^[0-9]+$ ]] || { echo "[motive] T_FIX 는 정수 또는 mid (Wan2.2 UniPC shift 5·50 step 가운데 = 833; part B)" >&2; exit 2; }
for v in EVAL_SEED MAX_STEPS; do [[ "${!v}" =~ ^[0-9]+$ ]] || { echo "[motive] ${v} 는 0 이상 정수: ${!v}" >&2; exit 2; }; done
[[ "${SEEDS}" =~ ^[0-9]+( [0-9]+)*$ ]] || { echo "[motive] SEEDS 는 '0 1 2' 꼴: ${SEEDS}" >&2; exit 2; }
[[ "$(tr ' ' '\n' <<< "${SEEDS}" | sort | uniq -d)" == "" ]] || { echo "[motive] SEEDS 에 같은 값이 두 번: ${SEEDS}" >&2; exit 2; }
[[ "${EVAL_SET}" =~ ^vpfirst[1-9][0-9]*$ ]] || { echo "[motive] EVAL_SET 은 vpfirst<N>: ${EVAL_SET}" >&2; exit 2; }
[[ "${FT_MODE}" == full || "${FT_MODE}" == lora ]] || { echo "[motive] FT_MODE 는 full|lora: ${FT_MODE}" >&2; exit 2; }
[[ "${MOT_REDUCE}" == mean || "${MOT_REDUCE}" == max ]] || { echo "[motive] MOT_REDUCE 는 mean|max" >&2; exit 2; }
case "${FLOW_MODE}" in track0|pair|delta) ;; *) echo "[motive] FLOW_MODE 는 track0|pair|delta: ${FLOW_MODE}" >&2; exit 2;; esac
[[ "${Q_TYPES}" =~ ^[a-z_]+(,[a-z_]+)*$ ]] || { echo "[motive] Q_TYPES 는 a,b,c: ${Q_TYPES}" >&2; exit 2; }
(( T % 4 == 1 && EVAL_T % 4 == 1 )) || { echo "[motive] T·EVAL_T = 4k+1 (Wan2.2 VAE)" >&2; exit 2; }
(( H % 16 == 0 && W % 16 == 0 )) || { echo "[motive] H·W 는 16 의 배수" >&2; exit 2; }
ALL_ARMS="base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise voe_ftwin wmreward_ftwin vjepa_feat_ftwin"
for arm in ${ARMS}; do [[ " ${ALL_ARMS} " == *" ${arm} "* ]] || { echo "[motive] 모르는 arm: ${arm} (${ALL_ARMS})" >&2; exit 2; }; done
for st in ${STAGES}; do case "${st}" in lists|latents|valid|flow|grads|voe|wmr|vjq|ftwin|voe_ft|wmr_ft|select|db|ft|gen|eval|dd|pgb|table) ;; *) echo "[motive] 모르는 단계: ${st}" >&2; exit 2;; esac; done
N_TYPES="$(tr ',' '\n' <<< "${Q_TYPES}" | wc -l)"; N_Q=$(( N_TYPES * Q_PER_TYPE ))
QHASH="$(printf '%s|%s|%s' "${Q_TYPES}" "${ALLOW_SHORT}" "${QUERY_FIXED:+$(sha256sum "${QUERY_FIXED}" 2>/dev/null | cut -c1-16)}" | sha256sum | cut -c1-8)"   # query 구성 (type 입력 순서·allow_short·검수 목록 내용; Codex r2)
MIN_SEC="$(awk -v t="${T}" -v f="${FPS}" 'BEGIN { printf "%.6g", t / f }')"   # T frame @ FPS 가 들어가는 clip (81/16 = 5.0625)
[[ -n "${D_MINSEC:-}" ]] && MIN_SEC="${D_MINSEC}"   # official: T/FPS = 5.0417 대신 352 판과 같은 5.0625 (적격 집합·pool 이 바뀌지 않게)
MIN_TAG=""
if [[ "${MOTIVE_MODE}" == online && -z "${CONFIG}" ]]; then   # online 기본 (작은 기능 확인): VoE·V-JEPA·WMReward 점수는 가운데 4 초를 씀 → clip ≥ 4 초 (Codex r1 newarms).
  M4="$(awk -v m="${MIN_SEC}" 'BEGIN { printf "%.6g", (m < 4.0 ? 4.0 : m) }')"   # arm 에 따라 pool 이 갈리지 않게 arm 과 무관하게 적용; a6000_12h·offline 은 5.06 그대로
  [[ "${M4}" != "${MIN_SEC}" ]] && MIN_TAG="/min=${M4}"; MIN_SEC="${M4}"
fi
if [[ -n "${MIN_SECONDS:-}" ]]; then   # MIN_SECONDS env 로 바꾸면 data key 에 /min=<값>
  awk -v m="${MIN_SECONDS}" -v t="${T}" -v f="${FPS}" 'BEGIN { exit !(m + 0 >= t / f - 1e-9) }' || { echo "[motive] MIN_SECONDS ${MIN_SECONDS} < T/FPS" >&2; exit 2; }
  M4="$(awk -v m="${MIN_SECONDS}" 'BEGIN { printf "%.6g", m }')"; [[ "${M4}" != "${MIN_SEC}" ]] && MIN_TAG="/min=${M4}"; MIN_SEC="${M4}"
fi
if [[ -f "${OPENVID_CSV}" ]]; then CSV_SHA="$(sha256sum "${OPENVID_CSV}" | cut -c1-8)"
elif [[ "${DRY_RUN}" == 1 ]]; then CSV_SHA=nocsv; else echo "[motive] OpenVid csv 없음: ${OPENVID_CSV}" >&2; exit 2; fi
WD_MODE="${MOTIVE_MODE}"; export WD_MODE
source "${ROOT}/shells/others/_paths.sh" || exit 2
GPU_STAGES=0; [[ " ${STAGES} " =~ \ (latents|flow|grads|voe|wmr|vjq|voe_ft|wmr_ft|ft|gen|eval|dd|pgb)\  ]] && GPU_STAGES=1
if [[ "${MOTIVE_MODE}" == online ]]; then
  export YIELD_GPU=0 GPU_WAIT=0
  if (( GPU_STAGES )); then
    [[ "${GPU:-}" =~ ^[23](,[23])?$ && "${GPU}" != 2,2 && "${GPU}" != 3,3 ]] || { echo "[motive] online: GPU=2 또는 3 (또는 2,3; 이 서버는 GPU 2·3 만)" >&2; exit 2; }
    export CUDA_VISIBLE_DEVICES="${GPU}"
    (( NUM_GPUS <= $(tr ',' '\n' <<< "${GPU}" | wc -l) )) || { echo "[motive] NUM_GPUS ${NUM_GPUS} > GPU (${GPU})" >&2; exit 2; }
  fi
else
  GPUS="${GPUS:-0,1,2,3}"; [[ "${GPUS}" =~ ^[0-9]+(,[0-9]+)*$ ]] || { echo "[motive] GPUS 는 0,1,…: ${GPUS}" >&2; exit 2; }
  (( GPU_STAGES )) && export CUDA_VISIBLE_DEVICES="${GPUS}"
  (( NUM_GPUS <= $(tr ',' '\n' <<< "${GPUS}" | wc -l) )) || { echo "[motive] NUM_GPUS ${NUM_GPUS} > GPUS (${GPUS})" >&2; exit 2; }
fi
export NUM_GPUS
CK=Wan2.2-TI2V-5B-Diffusers; WAN="${ROOT}/ckpt/original_ckpt/ours/${CK}"
VP1="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics"; VP2="${ROOT}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto"
RAFT="${ROOT}/ckpt/original_ckpt/evaluator/vbench/raft/models/raft-things.pth"
PROMPTS_ALL="$(baseline_dir VideoREPA)/evaluation/videophy/videophy.txt"; N_EVAL="${EVAL_SET#vpfirst}"   # phyco·main table 과 같은 VideoPhy prompt 목록
PGB_ASSET="${ROOT}/examples/assets/physical_aware/phygenbench/$( (( PGB_N <= 10 )) && echo online10 || echo full).csv"   # bench_all.sh 와 같은 자리
MW="$(_wd_base)/${CK}/motive"
DKEY="${CONFIG:+cfg=${CFGKEY}/}data=openvid-${CSV_SHA}/pool=${POOL_N}/q=${N_TYPES}x${Q_PER_TYPE}-${QHASH}/res=${H}x${W}x${T}/fps=${FPS}${MIN_TAG}"
DATA="${MW}/_data/${DKEY}/record"; LISTS="${DATA}/lists"; LAT="${DATA}/latents"; FLOW="${DATA}/flow/${FLOW_MODE}"; VOE_RAW="${DATA}/voe/vjepa_raw_v2"
VOEQ_RAW="${DATA}/voe_query/vjepa_raw_v2"; WMR_OUT="${DATA}/wmreward/scores.jsonl"; WMR_CSV="${DATA}/wmreward/scores.csv"   # 2026-11-30 baseline 2 개
FTW_CLIPS="${DATA}/ftwin_clips"; VOE_FT_RAW="${DATA}/voe_ftwin/vjepa_raw_v2"; VOEQ_FT_RAW="${DATA}/voe_query_ftwin/vjepa_raw_v2"   # 2026-12-02 FT 구간 (처음 T/FPS 초) 점수
WMR_FT_OUT="${DATA}/wmreward_ftwin/scores.jsonl"; WMR_FT_CSV="${DATA}/wmreward_ftwin/scores.csv"
POOL0="${LISTS}/pool.csv"; QUERY0="${LISTS}/queries.csv"; POOL="${LISTS}/pool_valid.csv"; QUERY="${LISTS}/queries_valid.csv"   # valid 뒤 = 모든 arm 의 pool
gkey() { echo "${DATA}/grads/mask=$1/red=${MOT_REDUCE}/t=${T_FIX}/proj=${PROJ}"; }   # gradient 는 mask 설정마다 한 번 (arm·FT 설정과 무관)
FTK="ft=${FT_MODE}/lr=${LR}/rep=${REPEAT}/gb=${GB}"; [[ "${FT_MODE}" == lora ]] && FTK+="/rank=${RANK}"; (( MAX_STEPS > 0 )) && FTK+="/steps=${MAX_STEPS}"
SEL_K="t=${T_FIX}/proj=${PROJ}/tau=${TAU}/frac=${FRAC}"
declare -A AKEY=([full_ft]="" [random]="frac=${FRAC}/" [motion_magnitude]="mask=${FLOW_MODE}/frac=${FRAC}/"
  [motive]="mask=${FLOW_MODE}/red=${MOT_REDUCE}/${SEL_K}/" [motive_wo_motion_mask]="mask=none/red=${MOT_REDUCE}/${SEL_K}/" [voe_surprise]="voe=v2/frac=${FRAC}/"
  [wmreward]="wmr=center4/frac=${FRAC}/" [vjepa_feat]="feat=s4f/mode=query/tau=${TAU}/frac=${FRAC}/"
  [voe_ftwin]="win=ft/voe=v2/frac=${FRAC}/" [wmreward_ftwin]="win=ft/wmr=whole/frac=${FRAC}/" [vjepa_feat_ftwin]="win=ft/feat=s4f/mode=query/tau=${TAU}/frac=${FRAC}/")
declare -A AMASK=([motive]="${FLOW_MODE}" [motive_wo_motion_mask]=none)
adir() { if [[ "$1" == base ]]; then echo "${MW}/base"; else echo "${MW}/$1/${DKEY}/${SEL_FROM:+sel=${SEL_FROM}/}${AKEY[$1]}${FTK}/seed=$2"; fi; }   # adir <arm> <FT seed>
# SEL_FROM=352x640: a6000_12h (352×640×81@16) 에서 만든 선택을 읽기만 함 (FT 설정은 그 선택이 있는 폴더 이름일 뿐)
SRC_DKEY="cfg=a6000_12h/data=openvid-${CSV_SHA}/pool=${POOL_N}/q=${N_TYPES}x${Q_PER_TYPE}-${QHASH}/res=352x640x81/fps=16"
SRC_POOL="${MW}/_data/${SRC_DKEY}/record/lists/pool_valid.csv"
SRC_META="${MW}/_data/${SRC_DKEY}/record/ftwin_clips/_meta"   # 원본 영상 sha256 기록 (sel_import 가 지금 파일과 대조)
src_sel() {   # src_sel <arm> <FT seed>: random 만 선택 seed (SEL_SEED, 없으면 FT seed) 폴더; 다른 arm 은 결정적이라 a6000_12h 의 seed=0 폴더
  local q=0; [[ "$1" == random ]] && q="${SEL_SEED:-$2}"
  echo "${MW}/$1/${SRC_DKEY}/${AKEY[$1]}ft=lora/lr=1e-5/rep=5/gb=1/rank=16/seed=${q}/record/selection"
}
if [[ -n "${SEL_FROM}" ]]; then
  [[ "${MIN_SEC}" == 5.0625 ]] || { echo "[motive] SEL_FROM 의 원본 pool 은 min_seconds 5.0625 → MIN_SECONDS 를 다르게 줄 수 없음 (지금 ${MIN_SEC})" >&2; exit 2; }
  for st in ${STAGES}; do case "${st}" in select|latents|ft|gen|eval|dd|pgb|table) ;; *) echo "[motive] SEL_FROM 과 함께 쓸 수 없는 단계: ${st} (select latents ft gen eval dd pgb table 만)" >&2; exit 2;; esac; done
  [[ " ${ARMS} " != *" full_ft "* ]] || { echo "[motive] SEL_FROM 에서 full_ft 는 뺌 (pool 전부의 latent 가 필요; 별도로)" >&2; exit 2; }
fi
aseeds() { if [[ "$1" == base ]]; then echo 0; else echo "${SEEDS}"; fi; }                                              # base 는 학습 없음 (seed 폴더 없음)
SETTING="${EVAL_SET}_seed${EVAL_SEED}_${EVAL_H}x${EVAL_W}x${EVAL_T}_fps${FPS}_nfe${EVAL_NFE}"
PGB_SETTING="pgb${PGB_N}_seed${EVAL_SEED}_${EVAL_H}x${EVAL_W}x${EVAL_T}_fps${FPS}_nfe${EVAL_NFE}"
if (( GEN_BATCH != 1 )); then SETTING+="_gb${GEN_BATCH}"; PGB_SETTING+="_gb${GEN_BATCH}"; fi   # batch 가 다르면 같은 seed 라도 영상이 다름 → 다른 폴더 (1 이면 이름 그대로)
NEED_DATA=0; NEED_FLOW=0; NEED_VOE=0; NEED_WMR=0; NEED_VJQ=0; NEED_FTW=0; NEED_VOE_FT=0; NEED_VJQ_FT=0; NEED_WMR_FT=0   # lists·latents = FT arm, flow = motion mask·크기 arm, voe = voe_surprise·vjepa_feat (pool 원자료),
for arm in ${ARMS}; do                                           # wmr = wmreward, vjq = vjepa_feat (query 원자료)
  [[ "${arm}" != base ]] && NEED_DATA=1; [[ "${arm}" == motive* || "${arm}" == motion_magnitude ]] && NEED_FLOW=1
  [[ "${arm}" == voe_surprise || "${arm}" == vjepa_feat ]] && NEED_VOE=1; [[ "${arm}" == wmreward ]] && NEED_WMR=1; [[ "${arm}" == vjepa_feat ]] && NEED_VJQ=1
  [[ "${arm}" == *_ftwin ]] && NEED_FTW=1; [[ "${arm}" == voe_ftwin || "${arm}" == vjepa_feat_ftwin ]] && NEED_VOE_FT=1
  [[ "${arm}" == vjepa_feat_ftwin ]] && NEED_VJQ_FT=1; [[ "${arm}" == wmreward_ftwin ]] && NEED_WMR_FT=1
done
[[ -n "${SEL_FROM}" ]] || (( ! NEED_FTW || (T == 81 && FPS == 16) )) || { echo "[motive] *_ftwin arm 은 T=81 FPS=16 만 (FT 구간 5.0625 초 = 24 fps 122 frame; ft_window)" >&2; exit 2; }
RUN_ID="$(echo ${ARMS} | tr ' ' '+')"; LOG="${MW}/_runs/${RUN_ID}/record/log/run_$(echo ${STAGES} | tr ' ' '+').log"   # 단계 묶음마다 log (동시 실행이 겹치지 않게)
if [[ "${DRY_RUN}" != 1 ]]; then
  for f in "${WAN}/model_index.json" "${PROMPTS_ALL}"; do [[ -e "${f}" ]] || { echo "[motive] 없음: ${f}" >&2; exit 2; }; done
  N_ALL="$(grep -cv '^[[:space:]]*\(#\|$\)' "${PROMPTS_ALL}")"; (( N_EVAL <= N_ALL )) || { echo "[motive] ${EVAL_SET}: prompt 는 ${N_ALL} 개뿐" >&2; exit 2; }
fi
detach_if_requested "motive_${RUN_ID}" "${LOG}" "${ORIG_ARGS[@]}"
echo "[motive] $(date '+%F %T') mode=${MOTIVE_MODE}/${WD_EXP} scale=$([[ ${MOTIVE_MODE} == offline ]] && echo "${SCALE}" || echo "online${CONFIG:+:${CONFIG}}") arms='${ARMS}' stages='${STAGES}' seeds='${SEEDS}'" \
     "gpu=${CUDA_VISIBLE_DEVICES:-none} num_gpus=${NUM_GPUS} data=${DKEY} ft=${FTK} eval=${SETTING}"
echo "[motive] 공정 조건: FT arm 은 같은 pool ($([[ -n "${SEL_FROM}" ]] && echo "${SRC_POOL#"${MW}"/}" || echo "${POOL#"${MW}"/}")), K = round(${FRAC}·N), 같은 FT (${FTK}), seed (${SEEDS}), random 선택 seed (${SEL_SEED:-FT seed 와 같음}), eval (${SETTING}); full_ft 만 pool 전부 (step 수 다름)"
# 2. [Run]
if [[ "${MOTIVE_MODE}" == online && "${DRY_RUN}" != 1 ]] && (( GPU_STAGES )); then
  if [[ "${SHARE_GPU_LOCK:-0}" == 1 ]]; then
    echo "[motive] lock 공유 실행 (SHARE_GPU_LOCK=1: workdir/online/_locks/a6000_gpu{${GPU}}.lock 을 잡지 않음)"
  else
    mkdir -p "${ROOT}/workdir/online/_locks"
    for g in ${GPU//,/ }; do
      exec {LFD}> "${ROOT}/workdir/online/_locks/a6000_gpu${g}.lock"
      flock -n "${LFD}" || { echo "[motive] GPU ${g} lock 을 다른 실행이 쥠 (같이 돌리려면 SHARE_GPU_LOCK=1)" >&2; exit 2; }
    done
  fi
fi
mkdir_r() { [[ "${DRY_RUN}" == 1 ]] || mkdir -p "$@"; }
has_arm() { [[ " ${ARMS} " == *" $1 "* ]]; }
NG=(--num_gpus "${NUM_GPUS}")
CHECK_LISTS=("${PY}" -m utils_local.motive.run_check lists --lists_dir "${LISTS}" --csv "${OPENVID_CSV}" --video_root "${OPENVID_ROOT}" --n_pool "${POOL_N}"
             --n_per_type "${Q_PER_TYPE}" --types "${Q_TYPES}" --min_seconds "${MIN_SEC}" --seed 0)
LISTS_X=(--allow_short "${ALLOW_SHORT}"); [[ -n "${QUERY_FIXED}" ]] && LISTS_X+=(--query_fixed "${QUERY_FIXED}")
CHECK_LISTS+=("${LISTS_X[@]}")
LISTS_OK=0
need_lists() {   # lists 뒤 단계: lists.json 의 설정 = 지금 설정 (한 실행에 한 번)
  (( LISTS_OK )) && return 0
  run_cmd "${CHECK_LISTS[@]}" || exit $?; LISTS_OK=1
}
VALID_OK=0
need_valid() {   # valid 뒤 수량 (Codex r4): pool_valid < POOL_N → 경고·기록 (K = valid 기준), query 유형별 수가 줄면 멈춤 (select 와 같은 규칙)
  (( VALID_OK )) && return 0; need_lists
  run_cmd "${PY}" -m utils_local.motive.run_check valid --lists_dir "${LISTS}" --n_pool "${POOL_N}" --frac "${FRAC}" --allow_query_loss "${ALLOW_QUERY_LOSS}" || exit $?
  VALID_OK=1
}
QLX=(); [[ "${ALLOW_QUERY_LOSS}" == 1 ]] && QLX=(--allow_query_loss 1)
check_sel_seed() {   # check_sel_seed <FT seed>: random arm 폴더의 selection.json 이 지금 선택 seed (SEL_SEED, 없으면 FT seed) 로 만든 것인지 (select 를 건너뛴 실행이 다른 선택을 쓰지 않게)
  run_cmd "${PY}" -m utils_local.motive.run_check sel_seed --selection "$(adir random "$1")/record/selection/selection.json" --seed "${SEL_SEED:-$1}" || exit $?
}
gen_one() {   # gen_one <arm> <seed> <prompts> <limit> <out> <videos_dir>
  local arm="$1" M; M="$(adir "$1" "$2")"; local MOD=utils_local.jepa_reward.gen XA=()
  if [[ "${arm}" != base ]]; then
    if [[ "${FT_MODE}" == full ]]; then MOD=utils_local.motive.gen_ft; XA=(--transformer "${M}/results/ckpt/transformer")
    else XA=(--lora "${M}/results/ckpt/lora.safetensors" --rank "${RANK}"); fi
  fi
  run_cmd "${PY}" -m "${MOD}" "${XA[@]}" --ckpt "${WAN}" --prompts "$3" --limit_prompts "$4" --n_seeds 1 --seed0 "${EVAL_SEED}" \
    --H "${EVAL_H}" --W "${EVAL_W}" --T "${EVAL_T}" --nfe "${EVAL_NFE}" --fps "${FPS}" --out "$5" --videos_dir "$6" --cpu_offload "${CPU_OFFLOAD}" --batch_size "${GEN_BATCH}" "${NG[@]}" || exit $?
}
eval_unit() {   # eval_unit <arm> <seed>: 같은 영상을 VideoPhy·VideoPhy-2 두 평가기로 (VideoPhy-2 는 파싱 실패만 다시 평가하는 vp2_retry 로)
  local M; M="$(adir "$1" "$2")"
  local EA=(--videos "${M}/results/${SETTING}" --captions "${M}/record/${SETTING}/captions.csv" --record_dir "${M}/record/${SETTING}/videophy" --batch_size "${VP_BATCH}" "${NG[@]}")
  run_cmd "${PY}" -m utils_local.physbench.videophy_eval --bench videophy --ckpt "${VP1}" --eval_dir "${M}/eval/videophy/${SETTING}" "${EA[@]}" || exit $?
  run_cmd "${PY}" -m utils_local.motive.vp2_retry --max_retry "${VP2_RETRY}" -- --bench videophy2 --ckpt "${VP2}" --eval_dir "${M}/eval/videophy2/${SETTING}" "${EA[@]}" || exit $?
}
dd_unit() {   # dd_unit <arm> <seed>: VBench Dynamic degree
  local M; M="$(adir "$1" "$2")"
  run_cmd "${PY}" -m utils_local.motive.dynamic_degree --videos "${M}/results/${SETTING}" --out "${M}/eval/dynamic_degree/${SETTING}" \
    --record "${M}/record/${SETTING}/dynamic_degree" --raft "${RAFT}" --batch_size 1 --device cuda "${NG[@]}" || exit $?
}
FOLLOW_DONE=0
follow_eval() {   # EVAL_FOLLOW=1: 생성이 끝난 arm·seed 부터 eval·dd (STAGES 에 있는 것만), 남은 것은 EVAL_FOLLOW_SEC 마다 다시 봄
  local pend=() u arm s M left t0; t0="$(date +%s)"
  for arm in ${ARMS}; do for s in $(aseeds "${arm}"); do pend+=("${arm}:${s}"); done; done
  while (( ${#pend[@]} )); do
    left=()
    for u in "${pend[@]}"; do
      arm="${u%%:*}"; s="${u#*:}"; M="$(adir "${arm}" "${s}")"
      if [[ "${DRY_RUN}" == 1 ]] || "${PY}" -m utils_local.motive.run_check gen_ready --captions "${M}/record/${SETTING}/captions.csv" --videos "${M}/results/${SETTING}"; then
        echo "[motive] follow: ${arm} seed ${s} 생성 끝남 → 평가"
        [[ " ${STAGES} " == *" eval "* ]] && eval_unit "${arm}" "${s}"
        [[ " ${STAGES} " == *" dd "* ]] && dd_unit "${arm}" "${s}"
      else left+=("${u}"); fi
    done
    pend=("${left[@]}")
    (( ${#pend[@]} )) || break
    (( $(date +%s) - t0 < EVAL_FOLLOW_MAX_H * 3600 )) || { echo "[motive] follow: ${EVAL_FOLLOW_MAX_H} 시간 동안 생성이 안 끝난 arm: ${pend[*]}" >&2; exit 3; }
    echo "[motive] follow: $(date '+%F %T') 생성 기다림 (${#pend[@]} 개: ${pend[*]}) → ${EVAL_FOLLOW_SEC} 초 뒤 다시"
    sleep "${EVAL_FOLLOW_SEC}"
  done
}
for st in ${STAGES}; do
  case "${st}" in
    lists) (( NEED_DATA )) || continue; mkdir_r "${LISTS}"
      run_cmd "${PY}" -m utils_local.motive.lists --csv "${OPENVID_CSV}" --video_root "${OPENVID_ROOT}" --n_pool "${POOL_N}" --n_per_type "${Q_PER_TYPE}" \
        --types "${Q_TYPES}" --min_seconds "${MIN_SEC}" --out_dir "${LISTS}" --seed 0 "${LISTS_X[@]}" || exit $?
      need_lists ;;
    latents) (( NEED_DATA )) || continue
      if [[ -n "${SEL_FROM}" ]]; then   # 가져온 선택의 합집합 clip 만 (pool 전부를 만들지 않음; 다른 arm 을 더하면 새 clip 만 더 만듦)
        UX=(); UK=""; for arm in ${ARMS}; do [[ "${arm}" == base ]] && continue; for s in $(aseeds "${arm}"); do UX+=(--sel "$(adir "${arm}" "${s}")/record/selection"); UK+="${arm}:${s};"; done; done
        U="${DATA}/sel_from=${SEL_FROM}/union_$(echo -n "${UK}${SEL_SEED}" | sha256sum | cut -c1-10).csv"
        run_cmd "${PY}" -m utils_local.motive.sel_import union "${UX[@]}" --pool_list "${SRC_POOL}" --out "${U}" || exit $?
        run_cmd "${PY}" -m utils_local.motive.latents --ckpt "${WAN}" --list "${U}" --video_root "${OPENVID_ROOT}" --out "${LAT}" \
          --T "${T}" --fps "${FPS}" --H "${H}" --W "${W}" --batch_size "${BATCH}" "${NG[@]}" || exit $?
        continue
      fi
      need_lists
      for L in "${POOL0}" "${QUERY0}"; do
        run_cmd "${PY}" -m utils_local.motive.latents --ckpt "${WAN}" --list "${L}" --video_root "${OPENVID_ROOT}" --out "${LAT}" \
          --T "${T}" --fps "${FPS}" --H "${H}" --W "${W}" --batch_size "${BATCH}" "${NG[@]}" || exit $?
      done ;;
    valid) (( NEED_DATA )) || continue; need_lists   # frame 이 모자라 latent 가 없는 clip 을 뺀 목록 → 이후 모든 단계·arm 이 씀 (part B)
      for part in "${POOL0}:${POOL}" "${QUERY0}:${QUERY}"; do
        run_cmd "${PY}" -m utils_local.motive.latents valid --ckpt "${WAN}" --list "${part%%:*}" --video_root "${OPENVID_ROOT}" --lat_dir "${LAT}" \
          --out "${part#*:}" --T "${T}" --fps "${FPS}" --H "${H}" --W "${W}" || exit $?
      done
      need_valid ;;
    flow) (( NEED_FLOW )) || continue; need_lists   # lists 출력 (pool.csv·queries.csv) 으로: latents·valid 와 따로·동시에 돌 수 있음 (빠진 clip 의 flow 는 select·grads 가 안 봄)
      for L in "${POOL0}" "${QUERY0}"; do
        run_cmd "${PY}" -m utils_local.motive.flow --list "${L}" --video_root "${OPENVID_ROOT}" --out "${FLOW}" \
          --T "${T}" --fps "${FPS}" --H "${H}" --W "${W}" --flow_mode "${FLOW_MODE}" --batch_size "${BATCH}" "${NG[@]}" || exit $?
      done ;;
    grads)
      for arm in motive motive_wo_motion_mask; do has_arm "${arm}" || continue; need_valid
        m="${AMASK[${arm}]}"; G="$(gkey "${m}")"; MK=motion; [[ "${m}" == none ]] && MK=none
        for part in pool:"${POOL}" query:"${QUERY}"; do
          k="${part%%:*}"; L="${part#*:}"
          run_cmd "${PY}" -m utils_local.motive.grads --ckpt "${WAN}" --list "${L}" --video_root "${OPENVID_ROOT}" --lat_dir "${LAT}" --flow_dir "${FLOW}" --out "${G}/${k}" \
            --mask "${MK}" --mot_reduce "${MOT_REDUCE}" --t "${T_FIX}" --eps_seed 0 --proj_dim "${PROJ}" --proj_seed 0 --batch_size "${BATCH}" "${NG[@]}" "${GX[@]}" || exit $?
          run_cmd "${PY}" -m utils_local.motive.grads merge --list "${L}" --grad_dir "${G}/${k}" --out "${G}/${k}.npz" || exit $?
        done
      done ;;
    voe) (( NEED_VOE )) || continue; need_lists   # V-JEPA 2 predictor 원자료 (main table voe arm 과 같은 code; clip 마다 npz, 이어 하기). pool.csv 로 (flow 와 같음)
      run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${POOL0}" --data_root "${OPENVID_ROOT}" --raw_ver v2 --center_sec 4.0 \
        --out "${VOE_RAW}" --batch_size "${VOE_BATCH}" "${NG[@]}" || exit $? ;;
    wmr) (( NEED_WMR )) || continue; need_valid   # WMReward 공식 surprise (clip 가운데 4 초, 원 fps; wmreward_pool docstring), clip 마다 jsonl 이어 하기
      run_cmd "${PY}" -m utils_local.motive.wmreward_pool --pool_list "${POOL}" --video_root "${OPENVID_ROOT}" --out "${WMR_OUT}" \
        --batch_size "${WMR_BATCH}" "${NG[@]}" || exit $? ;;
    vjq) (( NEED_VJQ )) || continue; need_valid   # query 의 V-JEPA 2 원자료 (pool 원자료 voe 와 같은 명령·설정)
      run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${QUERY}" --data_root "${OPENVID_ROOT}" --raw_ver v2 --center_sec 4.0 \
        --out "${VOEQ_RAW}" --batch_size "${VOE_BATCH}" "${NG[@]}" || exit $? ;;
    ftwin) (( NEED_FTW )) || continue; need_valid   # CPU: pool·query clip 의 처음 T/FPS 초 (FT 가 쓰는 구간) 를 lossless 로 (clip 마다 이어 하기)
      run_cmd "${PY}" -m utils_local.motive.ft_window --list "${POOL}" "${QUERY}" --video_root "${OPENVID_ROOT}" --out "${FTW_CLIPS}" --T "${T}" --fps "${FPS}" || exit $? ;;
    voe_ft) (( NEED_VOE_FT )) || continue; need_valid   # V-JEPA 2 원자료를 FT 구간 clip 전체 (center_sec 0) 에서; query 는 vjepa_feat_ftwin 만 씀
      run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${POOL}" --data_root "${FTW_CLIPS}" --raw_ver v2 --center_sec 0 \
        --out "${VOE_FT_RAW}" --batch_size "${VOE_BATCH}" "${NG[@]}" || exit $?
      (( NEED_VJQ_FT )) || continue
      run_cmd "${PY}" -m utils_local.physical_aware.vjepa_proxy.extract --list "${QUERY}" --data_root "${FTW_CLIPS}" --raw_ver v2 --center_sec 0 \
        --out "${VOEQ_FT_RAW}" --batch_size "${VOE_BATCH}" "${NG[@]}" || exit $? ;;
    wmr_ft) (( NEED_WMR_FT )) || continue; need_valid
      run_cmd "${PY}" -m utils_local.motive.wmreward_ftwin --pool_list "${POOL}" --video_root "${FTW_CLIPS}" --src_root "${OPENVID_ROOT}" --out "${WMR_FT_OUT}" \
        --batch_size "${WMR_BATCH}" "${NG[@]}" || exit $? ;;
    select)
      if [[ -n "${SEL_FROM}" ]]; then
        for arm in ${ARMS}; do [[ "${arm}" == base ]] && continue; for s in $(aseeds "${arm}"); do
          run_cmd "${PY}" -m utils_local.motive.sel_import copy --arm "${arm}" --src "$(src_sel "${arm}" "${s}")" --pool_list "${SRC_POOL}" --out_dir "$(adir "${arm}" "${s}")/record/selection" \
            --video_root "${OPENVID_ROOT}" --ref_meta "${SRC_META}" || exit $?
        done; done
        continue
      fi
      for arm in ${ARMS}; do [[ "${arm}" == base ]] && continue; need_valid
        for s in $(aseeds "${arm}"); do S="$(adir "${arm}" "${s}")/record/selection"
          case "${arm}" in
            full_ft) run_cmd "${PY}" -m utils_local.motive.select full --pool_list "${POOL}" --out_dir "${S}" || exit $? ;;
            random) run_cmd "${PY}" -m utils_local.motive.select random --pool_list "${POOL}" --frac "${FRAC}" --seed "${SEL_SEED:-${s}}" --out_dir "${S}" || exit $? ;;
            motion_magnitude) run_cmd "${PY}" -m utils_local.motive.select motion_mag --pool_list "${POOL}" --flow_dir "${FLOW}" --frac "${FRAC}" --out_dir "${S}" || exit $? ;;
            motive|motive_wo_motion_mask) G="$(gkey "${AMASK[${arm}]}")"
              run_cmd "${PY}" -m utils_local.motive.select motive --pool_grads "${G}/pool.npz" --query_grads "${G}/query.npz" --pool_list "${POOL}" \
                --query_list "${QUERY}" --tau_pct "${TAU}" --frac "${FRAC}" --out_dir "${S}" --name "${arm}" "${QLX[@]}" || exit $? ;;
            voe_surprise) run_cmd "${PY}" -m utils_local.motive.select voe --pool_list "${POOL}" --raw "${VOE_RAW}" --video_root "${OPENVID_ROOT}" \
                --frac "${FRAC}" --out_dir "${S}" --name voe_surprise || exit $? ;;
            wmreward) run_cmd "${PY}" -m utils_local.motive.select wmreward --pool_list "${POOL}" --scores "${WMR_CSV}" --video_root "${OPENVID_ROOT}" --frac "${FRAC}" --out_dir "${S}" \
                --name wmreward || exit $? ;;
            vjepa_feat) run_cmd "${PY}" -m utils_local.motive.select vjepa_feat --pool_list "${POOL}" --query_list "${QUERY}" --pool_raw "${VOE_RAW}" \
                --query_raw "${VOEQ_RAW}" --video_root "${OPENVID_ROOT}" --feat_key feat_s4f --mode query --tau_pct "${TAU}" --frac "${FRAC}" --out_dir "${S}" \
                --name vjepa_feat "${QLX[@]}" || exit $? ;;
            voe_ftwin) run_cmd "${PY}" -m utils_local.motive.select voe --window ft --pool_list "${POOL}" --raw "${VOE_FT_RAW}" --video_root "${FTW_CLIPS}" \
                --src_root "${OPENVID_ROOT}" --frac "${FRAC}" --out_dir "${S}" --name voe_ftwin || exit $? ;;
            wmreward_ftwin) run_cmd "${PY}" -m utils_local.motive.select wmreward --window ft --pool_list "${POOL}" --scores "${WMR_FT_CSV}" --video_root "${FTW_CLIPS}" \
                --src_root "${OPENVID_ROOT}" --frac "${FRAC}" --out_dir "${S}" --name wmreward_ftwin || exit $? ;;
            vjepa_feat_ftwin) run_cmd "${PY}" -m utils_local.motive.select vjepa_feat --window ft --pool_list "${POOL}" --query_list "${QUERY}" --pool_raw "${VOE_FT_RAW}" \
                --query_raw "${VOEQ_FT_RAW}" --video_root "${FTW_CLIPS}" --src_root "${OPENVID_ROOT}" --feat_key feat_s4f --mode query --tau_pct "${TAU}" \
                --frac "${FRAC}" --out_dir "${S}" --name vjepa_feat_ftwin "${QLX[@]}" || exit $? ;;
          esac
        done
      done ;;
    db)   # 고른 DB 끼리 비교 (CPU): Jaccard · flow 크기 · OpenVid motion·aesthetic score (첫 FT seed 의 선택; random 만 seed 마다 다름)
      SA=(); DK=""; s0="${SEEDS%% *}"
      for arm in ${ARMS}; do [[ "${arm}" == base ]] && continue; S="$(adir "${arm}" "${s0}")/record/selection/selected.csv"; SA+=(--sel "${arm}=${S}"); DK+="${S#"${MW}"/};"; done
      (( ${#SA[@]} )) || continue; need_lists
      DB="${DATA}/db_compare/$(echo ${ARMS} | tr ' ' '+')_$(echo -n "${DK}" | sha256sum | cut -c1-10)"
      FA=(); (( NEED_FLOW || NEED_FTW )) && FA=(--flow_dir "${FLOW}")   # ftwin arm 은 이미 있는 flow 를 읽기만 (flow 단계는 안 돎)
      run_cmd "${PY}" -m utils_local.motive.db_compare "${SA[@]}" --pool_list "${POOL}" --csv "${OPENVID_CSV}" "${FA[@]}" --n_boot "${N_BOOT}" --seed 0 --out_dir "${DB}" || exit $? ;;
    ft)
      for arm in ${ARMS}; do [[ "${arm}" == base ]] && continue
        for s in $(aseeds "${arm}"); do M="$(adir "${arm}" "${s}")"
          [[ "${arm}" == random ]] && check_sel_seed "${s}"
          FA=(); [[ "${FT_MODE}" == lora ]] && FA+=(--rank "${RANK}"); (( MAX_STEPS > 0 )) && FA+=(--max_steps "${MAX_STEPS}")
          run_cmd "${PY}" -m utils_local.motive.finetune --ckpt "${WAN}" --lat_dir "${LAT}" --selected "${M}/record/selection/selected.csv" \
            --out "${M}/results/ckpt" --log_dir "${M}/record/train" --mode "${FT_MODE}" --lr "${LR}" --repeat "${REPEAT}" --global_batch "${GB}" \
            --seed "${s}" "${NG[@]}" "${FA[@]}" || exit $?
        done
      done ;;
    gen)
      for arm in ${ARMS}; do for s in $(aseeds "${arm}"); do M="$(adir "${arm}" "${s}")"
        gen_one "${arm}" "${s}" "${PROMPTS_ALL}" "${N_EVAL}" "${M}/record/${SETTING}/gen" "${M}/results/${SETTING}"
        run_cmd "${PY}" -m utils_local.phyco.arm_eval captions --list "${M}/record/${SETTING}/gen/list.csv" --out "${M}/record/${SETTING}/captions.csv" || exit $?
      done; done ;;
    eval|dd)
      if [[ "${EVAL_FOLLOW}" == 1 ]]; then (( FOLLOW_DONE )) || follow_eval; FOLLOW_DONE=1; continue; fi
      for arm in ${ARMS}; do for s in $(aseeds "${arm}"); do "${st}_unit" "${arm}" "${s}"; done; done ;;
    pgb)   # 보조: PhyGenBench 오픈 경로 (bench_all.sh 의 one_bench 와 같은 순서: bench_plan prompts → gen → physvid_gen finish → phygenbench_eval)
      for arm in ${ARMS}; do for s in $(aseeds "${arm}"); do M="$(adir "${arm}" "${s}")"; R="${M}/record/${PGB_SETTING}"
        mkdir_r "${R}"
        run_cmd "${PY}" -m utils_local.physical_aware.bench_plan prompts --asset "${PGB_ASSET}" --n "${PGB_N}" --out "${R}" --gen_col caption || exit $?
        gen_one "${arm}" "${s}" "${R}/prompts.csv" 0 "${R}/gen" "${M}/results/${PGB_SETTING}"
        run_cmd "${PY}" -m utils_local.physical_aware.physvid_gen finish --out "${R}/gen" --videos_dir "${M}/results/${PGB_SETTING}" --captions "${R}/captions.csv" \
          --eval_captions "${R}/eval_captions.csv" --caption_period 0 || exit $?
        run_cmd "${PY}" -m utils_local.physbench.phygenbench_eval --videos "${M}/results/${PGB_SETTING}" --captions "${R}/captions.csv" \
          --eval_dir "${M}/eval/phygenbench/${PGB_SETTING}" --record_dir "${R}/phygenbench" || exit $?
      done; done ;;
    table)
      has_arm base || { echo "[motive] table 은 ARMS 에 base 가 있어야 함 (짝 비교 기준)" >&2; exit 2; }
      TA=(); TX=(); TK="n_boot=${N_BOOT};seeds=${SEEDS};pgb=${TABLE_PGB};verdict=${VERDICT};"
      NOTE=""; [[ -n "${SEL_FROM}" ]] && NOTE="선택은 ${SEL_FROM}×81@16 에서 만든 것을 재사용"
      for x in motive motive_wo_motion_mask motion_magnitude; do [[ -n "${SEL_FROM}" ]] && has_arm "${x}" && NOTE+=" [${x} = ${SEL_FROM} latent·flow 로 고른 선택]"; done
      if [[ -n "${SEL_SEED}" ]]; then TK+="sel_seed=${SEL_SEED};"; NOTE+="${NOTE:+; }random 선택 seed SEL_SEED=${SEL_SEED} (모든 FT seed 에서 같은 clip 묶음 → 선택을 다시 뽑는 변동은 CI 에 없음)"; fi   # 없으면 옛 hash 그대로
      [[ -n "${NOTE}" ]] && TX+=(--note "${NOTE}")
      if [[ -n "${PAIRS}" ]]; then TK+="pairs=${PAIRS};"; TX+=(--pairs "${PAIRS}"); fi
      if [[ -n "${PAIRS}" || "${SEEDS}" == *" "* ]]; then for arm in ${ARMS}; do [[ "${arm}" == base ]] || TX+=(--seed_ids "${arm}=${SEEDS// /,}"); done; fi   # FT seed ID (arm 마다; 짝 bootstrap 검증)
      if has_arm random; then for s in ${SEEDS}; do check_sel_seed "${s}"; done; fi
      for arm in ${ARMS}; do for s in $(aseeds "${arm}"); do M="$(adir "${arm}" "${s}")"; E="${M}/eval"; TK+="${arm}=${M#"${MW}"/};"
        X="man:${M}/record/${SETTING}/captions.csv,vp2:${E}/videophy2/${SETTING}/videophy2_per_video.csv,vp:${E}/videophy/${SETTING}/videophy_per_video.csv"
        X+=",dd:${E}/dynamic_degree/${SETTING}/dynamic_degree.jsonl"; [[ "${TABLE_PGB}" == 1 ]] && X+=",pgb:${E}/phygenbench/${PGB_SETTING}/phygenbench.json"
        TA+=(--arm "${arm}=${X}")
      done; done
      TH="$(echo -n "${TK}" | sha256sum | cut -c1-10)"   # 표 폴더 = arm 목록 + 각 arm·seed 설정 + bootstrap 수 지문 (다른 설정의 표를 덮지 않음; 내용은 table_arms.txt)
      TD="${MW}/_tables/${SETTING}/${RUN_ID}_${TH}"; mkdir_r "${TD}"; [[ "${DRY_RUN}" == 1 ]] || echo "${TK}" | tr ';' '\n' > "${TD}/table_arms.txt"
      CMP=voe_surprise:motive,voe_surprise:wmreward,voe_surprise:vjepa_feat   # *_ftwin 이 있으면 (구간 전 − FT 구간) 3 개와 FT 구간 arm 의 짝 3 개를 덧붙임
      (( NEED_FTW )) && TX+=(--expect_n "${N_EVAL}")                          # ftwin arm 이 있는 표: manifest 의 영상 수 = EVAL_SET 의 수
      (( NEED_FTW )) && CMP+=,voe_surprise:voe_ftwin,wmreward:wmreward_ftwin,vjepa_feat:vjepa_feat_ftwin,voe_ftwin:motive,voe_ftwin:random,wmreward_ftwin:random
      run_cmd "${PY}" -m utils_local.motive.table "${TA[@]}" --base base --ours voe_surprise --compare "${CMP}" --verdict "${VERDICT}" --n_boot "${N_BOOT}" --seed 0 "${TX[@]}" --out_dir "${TD}" || exit $? ;;
  esac
done
echo "[Done] motive arms='${ARMS}' stages='${STAGES}' $(date '+%F %T')"
