# MOTIVE·VoE shell 표 (part D, 2026-11-29; code 만 — GPU 미실행)

몸통 `shells/others/data_curation/motive_body.sh`. 입구 shell 은 ARM·MOTIVE_MODE 만 정하고 몸통을 exec 한다.
단계: `lists latents valid flow grads voe select db ft gen eval dd [pgb] table` (pgb = PhyGenBench 보조, 기본 밖).
`shells/README.md` 대응표에는 아직 넣지 않음 (그 파일은 다른 thread 소유).

| shell (online·offline 같은 자리) | arm (표 이름) | 하는 것 |
|---|---|---|
| `exp_main/data_curation/baselines/base.sh` | base | FT 없음, gen·eval·dd 만 (짝 비교 기준) |
| `exp_main/data_curation/baselines/full_ft.sh` | full FT | pool 전부 (`select full`) 로 FT — data 수가 달라 step 수가 다름 (예외로 기록) |
| `exp_main/data_curation/baselines/random.sh` | random | 무작위 K (선택 seed = FT seed) |
| `exp_main/data_curation/baselines/motion_magnitude.sh` | motion mag | flow 크기 상위 K |
| `exp_main/data_curation/ours/motive_wo_motion_mask.sh` | MOTIVE w/o MM | `grads --mask none` → `select motive --query_list … --name motive_wo_motion_mask` |
| `exp_main/data_curation/ours/motive.sh` | MOTIVE | `grads --mask motion` → `select motive --query_list …` |
| `exp_main/data_curation/ours/voe_surprise.sh` | ours (VoE surprise) | `vjepa_proxy.extract --raw_ver v2` (pool) → `select voe` (surprise 낮은 K) |
| `exp_main/data_curation/make_table.sh` | 7 arm | `motive.table` → table.md (주) · aux_table.md · compare_voe_surprise_vs_motive.md |
| `exp_main/data_curation/run_all.sh` | 7 arm | 공용 단계 한 번, arm·seed 마다 선택·FT·gen·eval·dd, db 비교, 표 |

## 실행

```
# online A6000 (기능 확인; GPU 2·3 만, GPU 마다 lock workdir/online/_locks/a6000_gpu<n>.lock)
GPU=2 bash shells/online/exp_main/data_curation/run_all.sh
GPU=2,3 NUM_GPUS=2 bash shells/online/exp_main/data_curation/ours/voe_surprise.sh
bash shells/online/exp_main/data_curation/make_table.sh                     # 표 (GPU 없음)
# 아주 작은 smoke (→ workdir/online/exp_smoke/…); lock 을 다른 작업이 쥐었으면 SHARE_GPU_LOCK=1
SMOKE=1 SHARE_GPU_LOCK=1 GPU=2 POOL_N=4 Q_TYPES=roll Q_PER_TYPE=1 H=128 W=224 T=17 FRAC=0.5 MAX_STEPS=2 EVAL_SET=vpfirst1 \
  bash shells/online/exp_main/data_curation/run_all.sh
# online 실행용 A6000 12 h 판 (352×640×81 = base 영상이 깨지지 않는 최소 해상도; 2026-11-29 시간 재기)
CONFIG=a6000_12h GPU=2 bash shells/online/exp_main/data_curation/run_all.sh
#   train_64k (1600 clip, 5.06 s 이상 1327) 로는 query 10 type × 5 가 16 개만 나옴 (bounce·roll·swing 0; CPU 확인 2026-11-29)
#   → ALLOW_SHORT=1 (모자란 채로 기록하고 계속), 더 큰 OPENVID_ROOT, 또는 QUERY_FIXED=<검수 csv>, 또는 Q_TYPES/Q_PER_TYPE 를 줄임
CONFIG=a6000_12h ALLOW_SHORT=1 GPU=2 bash shells/online/exp_main/data_curation/run_all.sh
#   GPU 한 장에서 앞 단계를 동시에 (쓰는 파일이 겹치지 않음; flow·voe 는 lists 의 pool.csv 로, 이후 단계는 *_valid.csv 만 봄)
E="CONFIG=a6000_12h ALLOW_SHORT=1 GPU=2"; R=shells/online/exp_main/data_curation/run_all.sh
env $E STAGES=lists bash $R
env $E SHARE_GPU_LOCK=1 DETACH=1 STAGES="latents valid" bash $R
env $E SHARE_GPU_LOCK=1 DETACH=1 STAGES=flow bash $R
env $E SHARE_GPU_LOCK=1 DETACH=1 STAGES=voe bash $R
#   (셋 다 끝난 뒤) 나머지
env $E STAGES="grads select db ft gen eval dd table" bash $R
#   grads 는 a6000_12h 에서 --proj_cache_gb 20 (GRAD_PROJ_CACHE_GB; 8.2 s/clip, peak 40.7 GB). T_FIX=mid 면 t=833 (기본 751).
# offline H100×4: SCALE=p1k (기본) 또는 SCALE=paper
GPUS=0,1,2,3 bash shells/offline/exp_main/data_curation/run_all.sh
SCALE=paper GPUS=0,1,2,3 bash shells/offline/exp_main/data_curation/run_all.sh
# PhyGenBench 보조 (기본 단계 밖)
STAGES=pgb GPUS=0,1,2,3 bash shells/offline/exp_main/data_curation/run_all.sh && TABLE_PGB=1 bash shells/offline/exp_main/data_curation/make_table.sh
```
Dry-run `DRY_RUN=1 …`, Detach `DETACH=1 …`, 단계만 `STAGES="gen eval dd" …`, arm 묶음 `ARMS="base random motive voe_surprise" …`, FT seed `SEEDS="0 1 2"`.

## 기본값

| | online (기능 확인) | online CONFIG=a6000_12h | offline SCALE=p1k (기본) | offline SCALE=paper |
|---|---|---|---|---|
| pool → 선택 DB | 40 (train_64k) → K = 4 | 1000 (train_64k) → K = 100 | 1000 → K = 100 (full FT = 1000) | 10000 → K = 1000 |
| query | roll,spin × 1 | 10 type × 5 (train_64k 로는 모자람, 위) | 10 type × 5 = 50 | 10 type × 5 |
| 해상도 (학습·평가) | 256×448×33, fps 16 | 352×640×81, fps 16 | 480×832×81, fps 16 | 같음 |
| FT | lora r16, lr 1e-5, rep 1, gb 1, max_steps 20 (full_ft 는 pool 일부만) | lora r16, lr 1e-5, rep 5, gb 1 (A6000 은 5B full FT 불가 → LoRA) | full, lr 1e-5, rep 50, gb 4 (요약본 기준, 확인 안 됨) | 같음 |
| FT seed | 0 | 0 | 0 1 2 | 0 1 2 |
| 평가 | vpfirst2, nfe 20 | vpfirst50, nfe 50 | vpfirst100 (같은 영상을 VideoPhy·VideoPhy-2 로), gen seed 1, nfe 50 | vpfirst50 |
| 판정 줄 | 없음 (VERDICT=0, "기능 확인, 판정 없음") | 있음 | 있음 | 있음 |
| GPU | GPU=2\|3\|2,3 | GPU=2, NUM_GPUS=1 | GPUS=0,1,2,3, NUM_GPUS=4 | 같음 |
| data key 앞 | — | cfg=a6000_12h/ | — | — |

FLOW_MODE: pair (기본, Codex r2; 이웃 frame 사이 flow = 논문 §2.1 의 frame 간 optical flow) | track0 (AllTracker frame 0 기준 누적 변위; §3.4 의 모호한 AllTracker 출력 설명의 다른 해석) | delta.
FT 결정성: 본 실행은 GPU 1 장. N>1 은 같은 sample·순서, all-reduce 합산 순서에 따른 bf16 수치 차이만 (part C 의 N=1 vs 2 CPU 시험 1e-6).
offline OPENVID_ROOT 기본은 datasets/openvid/videos — 오프라인 서버에서 확인 필요.

## 표 (make_table)

- 주 표 `table.md`: 열 4 개 = VideoPhy SA↑·PC↑ (≥0.5 비율), VideoPhy-2 SA↑·PC↑ (≥4 비율). 값은 0–1 소수 2 자리 + [95% CI].
  행 순서 = base, full FT, random, motion mag, MOTIVE w/o MM, MOTIVE, ours (VoE surprise).
  최고 표시는 `physbench/b19_table` 방식을 따른다: baseline 묶음과 ours 묶음 각각의 최고 행 이름 뒤에 `<sup>*</sup>`.
  기준은 VideoPhy-2 PC≥4 이고, 동률이면 SA≥4 → VideoPhy PC → SA 순으로 본다.
- FT seed 가 여러 개면 영상 (= prompt·gen seed) 마다 seed 평균을 먼저 내고, 그 뒤 영상 단위 bootstrap.
- 영상 집합 기준 = 생성 manifest (`record/<setting>/captions.csv`). 모든 arm·seed·원천이 같아야 하고, 다르면 멈춤.
  VideoPhy-2 점수가 1–5 밖이면 (파싱 실패 0) 표를 만들지 않고 그 영상을 알린다.
- 보조 `aux_table.md`: VideoPhy-2 SA·PC 평균 (1–5), Dynamic degree (VBench), [PhyGenBench Avg (TABLE_PGB=1)], 그리고 base 와의 Δ.
- 판정 `compare_voe_surprise_vs_motive.md`: VideoPhy-2 PC≥4 (주)·SA≥4·VideoPhy SA·PC 의 짝 bootstrap CI 와 부호 p.
  판정 한 줄 = VoE 가 더 높음 / MOTIVE 가 더 높음 / 유의한 차이를 확인하지 못함 (CI 가 0 포함). Dynamic degree 는 보조 줄.
- `compare.md`: 머리말 판정 기준의 짝 전부 (VoE·MOTIVE 각각 − base·random·motion mag·full FT, MOTIVE − w/o MM, VoE − MOTIVE), 기준마다 판정 한 줄.
  full FT 줄은 "대가가 있다 / 근거 없음 / 더 좋다" 로 읽음. online 기능 확인은 숫자만, 판정 글 = "기능 확인, 판정 없음".
- DB 비교 `_data/<data key>/record/db_compare/<arms>_<hash>/db_compare.{md,json}`:
  arm 쌍 Jaccard, 고른 clip 의 flow mag_mean, OpenVid motion·aesthetic score 평균 + CI (pool 전체 행 포함).

## 출력 자리 (DESIGN §3 와 다른 점)

- data key = `[cfg=<CONFIG>/]data=openvid-<csv sha 앞 8>/pool=<N>/q=<type 수>x<Q_PER_TYPE>-<hash 8>/res=<H>x<W>x<T>/fps=<FPS>`.
  hash 8 = type 목록 (입력 순서 그대로)·ALLOW_SHORT·QUERY_FIXED 내용.
  lists 뒤 단계는 `motive.run_check lists` 로 lists.json 의 설정 (allow_short·query_fixed 포함)·csv sha·KEYWORDS·산출물 (queries.csv·pool.csv) sha 를 확인한다.
- `latents valid` 뒤의 `lists/{pool,queries}_valid.csv` 를 이후 모든 단계·arm 이 쓴다 (같은 pool·같은 K).
- gradient 는 `_data/…/record/grads/mask=<m>/red=<r>/t=<t>/proj=<d>/` 에 둔다 (mask 설정마다 한 번).
  DESIGN 은 arm record 아래였지만, 공용 단계는 한 번만 돌리려고 옮겼다. VoE 원자료는 `_data/…/record/voe/vjepa_raw_v2`.
- arm 폴더 = `<arm>/<data key>/<arm k=v>/<ft k=v>/seed=S`. ft k=v = ft/lr/rep/gb, lora 면 + rank, MAX_STEPS > 0 이면 + steps. base 는 `base/`.
- 평가 setting = `vpfirst<N>_seed<S>_<H>x<W>x<T>_fps<FPS>_nfe<NFE>`. PhyGenBench 는 `pgb<N>_…`.
- 표 = `_tables/<setting>/<arms>_<hash>/`. hash 에 arm·seed 폴더·N_BOOT·SEEDS·TABLE_PGB 가 들어간다.
- `utils_local/check/check_layout.py` 의 workdir 규칙 (`<ckpt>/<method>/<k=v>/{results,eval,record}`) 과는 맞지 않는다 (phyco 와 같이 `motive/<arm>/…`).
  기본 check_layout.sh 대상 (_rows) 밖이라 경고는 없다.

## Codex r3 반영 (2026-11-29)

- 결합 판정 (compare.md 첫머리): VoE·MOTIVE 각각, VideoPhy-2 PC≥4 짝 CI 하한이 base·random·motion mag **모두** 에 대해 > 0 → 예,
  하나라도 상한 < 0 → 아니오, 그 밖 → 확인하지 못함, arm 이 빠지면 보류. full FT 는 비교 줄만 (비열등성 검정 없음).
- VideoPhy-2 파싱 실패 (0): eval 단계가 `utils_local.motive.vp2_retry` 로 실패 영상의 record 줄만 지우고 다시 평가한다 (VP2_RETRY, 기본 2 번).
  그래도 남으면 `record/<setting>/videophy/videophy2_retry.json` 에 목록이 남고, 표는 멈춘다.
- gen 과 eval 을 겹쳐 돌리기:
  `STAGES=gen …` 와 `EVAL_FOLLOW=1 SHARE_GPU_LOCK=1 STAGES="eval dd" …` 를 따로 띄운다.
  eval 쪽은 생성이 끝난 arm·seed (captions.csv + 영상 전부, `run_check gen_ready`) 부터 처리하고, 남은 것은 EVAL_FOLLOW_SEC (300 초) 마다 다시 본다.
- 입구 인자 `--num_gpus N` (= NUM_GPUS). 모르는 인자는 거부한다.
- run_check lists:
  - 적격 집합 fingerprint 를 다시 계산한다. lists.json 에 eligible_sha256 이 없으면 경고만 한다 (지금 실행과 호환).
  - --query_fixed 를 주면 query_fixed_sha256 이 꼭 있어야 하고 같아야 한다.
- dynamic_degree: RAFT 지문은 전체 sha256, worker 의 --device 는 cuda 로 맞춘다.
- gen_ft: sha cache 는 `workdir/_cache/gen_ft_sha/` 에 둔다.
- T_FIX 751·FLOW_MODE pair 기본 유지 (결정). Codex 반론 (Appendix F.1 가운데 시점 → mid, 식 12 → track0) 은 몸통 머리말에 기록하고, 별도 실험 선택지로 남긴다.

## Codex r4 반영 (2026-11-29)

- valid 뒤 수량 검사 (`run_check valid`; valid 단계 끝과 grads·select 앞에서 한 번):
  - pool_valid < POOL_N 이면 경고하고 `lists/valid_check.json` 에 기록한다. K = max(1, floor(FRAC·N_valid + 0.5)) 로 select 와 같은 식.
  - query 유형별 수가 queries.csv 보다 줄면 멈춘다. ALLOW_QUERY_LOSS=1 이면 경고만 하고, select motive 에도 `--allow_query_loss 1` 을 넘긴다.
- 판정 문구 통일: 결합 판정 = base·random·motion mag **모두** 에 대해 PC≥4 CI 하한 > 0. full FT 는 참고 비교만 (비열등성 검정 없음).
  몸통과 입구 shell 머리말을 이 규칙에 맞췄다.
- CI:
  - FT seed 1 개면 영상 bootstrap 이고, 표 아래에 "FT seed 1 개 — seed 변동은 CI 에 반영 안 됨 (조건부 결과)" 를 적는다.
  - 여러 개면 seed × 영상 2 단계 bootstrap (`table.boot2`: 영상 index 를 공유한 짝, arm 마다 seed 재표집).
- 출력 경로 제한 (`motive.outpath.check_out`, ROOT/workdir·ckpt 아래만): dynamic_degree (out·record) · table (out_dir) · vp2_retry (record·eval) · gen_ft sha cache.
- 남은 문제: lists.py 가 eligible_sha256 을 아직 기록하지 않는다. 그래서 run_check 는 적격 집합이 바뀌어도 경고만 한다 (part C 의 lists.py 수정 필요).
- 남은 문제 (Codex r4 MAJOR, 결정대로 유지):
  - FT 의 N 결정성: 본 실행은 N=1.
  - FLOW_MODE pair 와 track0: 두 해석을 별도 실험으로 보고하고, 기본 결과를 논문 식의 확정 재현으로 보지 않는다.

## baseline arm 2 개 추가 (2026-11-30): vjepa_feat · wmreward

| shell | arm (표 이름) | 하는 것 |
|---|---|---|
| `exp_main/data_curation/baselines/vjepa_feat.sh` | V-JEPA feat | `vjq` (query V-JEPA 원자료 → `_data/…/voe_query/vjepa_raw_v2`) + pool 원자료 (`voe`) → `select vjepa_feat --feat_key feat_s4f --mode query` |
| `exp_main/data_curation/baselines/wmreward.sh` | WMReward | `wmr` (`wmreward_pool` → `_data/…/wmreward/scores.{jsonl,csv}`) → `select wmreward --video_root` (surprise 낮은 K) |

- arm 폴더: `wmreward/<data key>/wmr=center4/frac=…/<ft>/seed=S`, `vjepa_feat/<data key>/feat=s4f/mode=query/tau=…/frac=…/<ft>/seed=S`.
  data key·FT (ft=lora/lr=1e-5/rep=5/gb=1/rank=16)·eval setting 은 기존 7 arm 과 같다. 기존 arm 의 폴더·결과는 그대로 다시 쓴다.
- 표: 9 행 (base, full FT, random, motion mag, V-JEPA feat, WMReward, MOTIVE w/o MM, MOTIVE, ours (VoE surprise)). baseline 묶음 = ours 를 뺀 8 개.
  - 판정 파일 `compare_voe_surprise_vs_{motive,wmreward,vjepa_feat}.{md,json}`.
  - compare.md 의 결합 판정은 그대로 (base·random·motion mag). wmreward·vjepa_feat 는 아래 참고 줄.
- 표 폴더 이름 = arm 목록 hash 라, 9 arm 표는 새 폴더에 생긴다.

### 실행 (a6000_12h, 두 GPU: arm 마다 GPU 한 장 — ft 는 arm 마다 GPU 1 장이 빠름)
```
E="CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root SHARE_GPU_LOCK=1"
D=shells/online/exp_main/data_curation
env $E GPU=2 DETACH=1 STAGES="wmr select ft gen eval dd" bash $D/baselines/wmreward.sh       # GPU2: WMReward 점수 → 선택 → FT → 생성 → 평가
env $E GPU=3 DETACH=1 STAGES="vjq select ft gen eval dd" bash $D/baselines/vjepa_feat.sh     # GPU3: query 원자료 (이미 돌던 것 이어서) → …
# 두 process 가 끝난 뒤 (CPU): 9 arm DB 비교 + 표
env $E STAGES="db table" bash $D/run_all.sh
# (점수 단계만 두 GPU 로 나눠 빨리: wmr·vjq 는 clip 단위 multi_gpu)
env $E GPU=2,3 NUM_GPUS=2 ARMS="wmreward vjepa_feat" STAGES="wmr vjq" bash $D/run_all.sh
```
`GPU=2,3 NUM_GPUS=2` 는 wmr·vjq·gen·eval·dd 에서 clip·영상을 두 GPU 로 나눈다. ft 는 torch.distributed 로 global batch 1 을 나누는 것이라 이득이 적다.
그래서 ft 는 위처럼 arm 마다 GPU 를 따로 쓰는 편이 낫다.

## Codex r1 (새 arm) 반영 (2026-12-01)

- table:
  - manifest 에 caption·prompt 열이 없거나 값이 비면 멈춘다.
  - seed 가 여럿이고 두 arm 의 seed 수가 같으면 같은 seed ID (같은 SEEDS 순서) 를 짝으로 함께 재표집한다.
- online 기본 (CONFIG 없음): min_seconds = max(T/FPS, 4.0) (가운데 4 초 점수용). 4 초로 올라가면 data key 에 `/min=4` 가 붙는다.
  arm 과 무관하게 적용해 pool 이 arm 마다 갈리지 않게 했다. a6000_12h·offline 은 5.0625 그대로.
- wmreward.sh 머리말: 가운데 4 초를 24 fps 96 frame 으로 다시 고름.
- 남은 문제 (고치지 않고 기록):
  - (a) 선택 구간과 학습 구간이 다를 수 있다. VoE·V-JEPA feat·WMReward 점수는 원본 가운데 4 초이고, FT latent·MOTIVE gradient·flow 는 clip 시작부터 81 frame (16 fps, 5.06 초) 이다. voe_surprise 는 이미 이 조건으로 실행됐다.
  - (b) DKEY 에 OPENVID_ROOT·적격 집합 지문이 없다. lists.py 의 eligible_sha256 도 미기록이라 run_check 는 경고만 한다.
  - (c) keyword query 는 미검수다 (QUERY_FIXED 권장).
  - (d) N>1 FT 는 bf16 수치 차이가 생길 수 있다 (본 실행 N=1).

## SEL_SEED · PAIRS · base 해상도 비교 (2026-12-02)

- `SEL_SEED` (random arm 의 선택 seed, 기본 = FT seed 와 같음): `SEL_SEED=0 SEEDS="1 2"` 이면 random 은 seed 0 의 clip 묶음을 그대로 쓰고 FT seed 만 바뀐다.
  - 폴더 key 는 그대로다. 같은 폴더에 다른 선택 seed 의 selection 이 있으면 select 가 멈춘다. select 를 건너뛴 ft·table 도 `run_check sel_seed` 로 대조한다.
  - 값을 주면 log, 표 아래 한 줄, 표 폴더 hash 에 들어간다. 안 주면 옛 hash·명령 그대로다.
  - 한계: 선택을 고정하므로 random 을 다시 뽑을 때의 변동은 CI 에 없다.
- `PAIRS=random:motive`: 표 폴더에 `seed_table.{md,json}` (arm × FT seed, seed 평균, seed 별 차이) 와 `compare_random_vs_motive.{md,json}` (seed × 영상 2 단계 bootstrap CI, 부호 p) 를 더한다.
  - 실제 9 arm 표를 다시 만들어 기존 9 파일과 byte 까지 같고 폴더 hash 도 같음을 확인했다.
- `utils_local/motive/res_compare.py` (`table`·`sheets`): base 의 두 해상도 비교와 contact sheet. 깨짐은 사람이 `broken_labels.csv` 에 표시하고 수만 센다.

```
E="CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root"; R=shells/online/exp_main/data_curation/run_all.sh
env $E GPU=3 ARMS="random motive" SEEDS="1 2" SEL_SEED=0 STAGES="select ft gen eval dd" bash $R
env $E ARMS="base random motive" SEEDS="0 1 2" SEL_SEED=0 PAIRS=random:motive STAGES=table bash $R
B=workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/base; S=vpfirst50_seed0_480x832x81_fps16_nfe50,vpfirst50_seed0_352x640x81_fps16_nfe50
python -m utils_local.motive.res_compare sheets --base_dir $B --settings $S && python -m utils_local.motive.res_compare table --base_dir $B --settings $S
```
- Codex r1 (seed_res) 반영: FT seed 가 여럿이면 table 에 arm 마다 `--seed_ids <arm>=0,1,…` 이 필요하다 (몸통이 넘김; 같은 수인데 ID·순서가 다르면 멈춤). 판정 글은 n_boot ≥ 1000 일 때만.
  res_compare 표 폴더 = `<A>_vs_<B>/<설정·입력 hash>/`.
- 남은 문제 (SEL_SEED 와 무관한 기존 동작, 고치지 않음): min_seconds ≥ 4 초 보정은 online 기본 (CONFIG 없음) 에만 있다. 다른 설정에서 T/FPS < 4 초로 돌리면 WMReward 선택이 멈추고 VoE 원자료도 짧은 clip 에서 실패할 수 있다.

## FT 구간 점수 arm 3 개 (2026-12-02): voe_ftwin · wmreward_ftwin · vjepa_feat_ftwin

- 원래 arm 과 선택 규칙·K·FT·eval 이 같고, 점수만 clip 가운데 4 초 대신 FT 가 쓰는 처음 81/16 초에서 잰다 (`ft_window`, `select --window ft`). online CONFIG=a6000_12h 만 (T=81 FPS=16).
- 단계 (기본 STAGES 에는 없음): `ftwin` (CPU) → `voe_ft` (pool·query 원자료; query 는 vjepa_feat_ftwin 만) → `wmr_ft` → select …
  자료: `_data/<data key>/record/{ftwin_clips, voe_ftwin, voe_query_ftwin, wmreward_ftwin}`. arm 폴더 key 는 `win=ft/…`.
- 표: "(FT 구간)" 3 행을 맨 아래에 붙인다. 최고 표시 묶음 밖이라 기존 행의 글자는 바뀌지 않는다. 짝 6 개를 더한다 (구간 전 − FT 구간 3, VoE(FT)−MOTIVE, VoE(FT)−random, WMReward(FT)−random).
- 입구: `ours/voe_ftwin.sh`, `baselines/{wmreward_ftwin,vjepa_feat_ftwin}.sh`. run_all·make_table 기본 ARMS 는 그대로 (ARMS 로 준다).

```
E="CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root"; D=shells/online/exp_main/data_curation; N="voe_ftwin wmreward_ftwin vjepa_feat_ftwin"
env $E ARMS="$N" STAGES=ftwin bash $D/run_all.sh                                              # CPU (GPU 안 씀)
env $E ARMS="$N" GPU=3 STAGES="voe_ft wmr_ft select ft gen eval dd" bash $D/run_all.sh        # GPU3 한 장, 순서대로
env $E ARMS="voe_surprise wmreward vjepa_feat $N" STAGES=db bash $D/run_all.sh                # CPU: 옛 3 + 새 3 DB
env $E ARMS="base full_ft random motion_magnitude vjepa_feat wmreward motive_wo_motion_mask motive voe_surprise $N" STAGES=table bash $D/run_all.sh   # CPU
```
- Codex r1 (ftwin_sh) 반영: *_ftwin 입구는 자기 arm 만 받는다. ftwin arm 이 있는 표는 `--expect_n` (EVAL_SET 의 수) 로 manifest 영상 수를 확인한다 (ftwin 이 없는 호출은 인자도 그대로).
  실제 점수 구간: VoE·V-JEPA feat = 24 fps frame 0–108 (window 4), WMReward = 0–119 (window 27; 마지막 2 frame 안 봄).
- 남은 문제 (Codex r1 ftwin_sh, 고치지 않음): pool video 가 하위 폴더에 있는 경우 (우리 data 는 전부 `<id>.mp4`), db_compare 지문, 적격 집합 지문, N>1 FT 수치 차이, keyword query 미검수, FLOW_MODE pair, 원래 3 arm 의 가운데 4 초 점수.

## CONFIG=official (704×1280×121 24 fps) · SEL_FROM (2026-12-02)

- `CONFIG=official`: 생성·FT 크기 704×1280×121, 24 fps, NFE 50, guidance 5.0 (gen.py 기본), min_seconds 5.0625 고정, proj_cache 8 GB. data key 앞 `cfg=official_704x1280x121_24fps`. 크기를 바꾸면 멈춘다.
- `SEL_FROM=352x640` (official 만): a6000_12h 의 selection.json·selected.csv 를 읽기만 해서 복사한다 (`sel_import`; 새 폴더 key `sel=352x640/`, 원본 경로·sha 기록). latent 는 선택 합집합 clip 만.
  단계는 `select latents ft gen eval dd pgb table` 만 쓴다 (run_all.sh 는 STAGES 를 줄 것). full_ft 는 제외. motive·motive_wo_motion_mask·motion_magnitude 는 352×640 에서 고른 선택이라 표 아래에 적는다.
- `CPU_OFFLOAD` (0|1)·`GEN_BATCH`·`GRAD_PROJ_CACHE_GB`·`MIN_SECONDS` (바꾸면 key 에 `/min=`).
- `vbench_all_arms.sh`: SETTING·ARMS 로 다른 설정과 ftwin 3 arm (기본 9 arm 그대로), CONFIG=official.

```
E="CONFIG=official OPENVID_ROOT=datasets/openvid/motive_root GPU=3 SEL_FROM=352x640"; R=shells/online/exp_main/data_curation/run_all.sh
env $E ARMS="base random motive wmreward_ftwin voe_ftwin" STAGES="select latents ft gen eval dd table" bash $R
```
- Codex r1 (official) 반영:
  - sel_import 는 pool 전부의 지금 원본 sha256 을 ftwin_clips/_meta 의 기록과 대조한다 (기록이 없거나 다르면 멈춤). 그 기록은 2026-12-02 의 것이라 선택 (11-29·30) 뒤 그 전까지의 변경은 못 본다.
    따로 확인: pool 1000 개의 wmreward 점수 (11-30) video_sha 와 _meta 의 sha 가 1000/1000 같다 (2026-12-02).
  - 폴더째 설치 (끊겨도 다시 됨), SEL_FROM 은 MIN_SECONDS 5.0625 만, SEL_SEED 는 random 만 (다른 arm 의 원본은 seed=0), GEN_BATCH ≠ 1 이면 설정 이름 끝에 `_gb<N>`.
  - vbench_all_arms: data key 비교에 min·sel 포함, 가중치가 모자라거나 평가할 arm 이 없으면 exit 2.
- 남은 문제 (Codex r1 official, 고치지 않음): 적격 집합 경고만, keyword query, FLOW_MODE pair, 원래 3 arm 의 가운데 4 초, N>1 FT 수치 차이, T_FIX 751, `~/.cache`·`~/tmp` 를 만들 수 있는 공통 초기화.
