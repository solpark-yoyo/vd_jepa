# Detection metric 사전 조사 (A6000, 2026-12-02 04:28–04:35 UTC)

읽기 전용 조사 (GPU 실행·코드 수정 없음). ROOT = `/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0`. P = `utils_local/physical_aware`, VP = `P/vjepa_proxy`.
코드 동작·CLI 는 코드를 읽어 적은 것이고 실행하지 않았다. [확인] = 두 번째로 직접 본 것 (나머지는 서브 에이전트가 읽은 결과).

## 0. 요약

| 항목 | 상태 |
|---|---|
| VoE surprise | 있음. V-JEPA 2 ViT-L, batch·resume·`--num_gpus` 는 GPU 단계 (extract.py) 에 있음 |
| WMReward | 있음 (공식 surprise 이식). 단 ViT-L (공식 기본은 ViT-g, ViT-g ckpt 는 확인한 ckpt 폴더에 없음) |
| VideoMAE score | 구현 없음 (문자열 검색 기준). ckpt 는 VideoMAEv2 ViT-B distill 하나뿐 |
| GEOPHYS (2606.20707) | code·ckpt 못 찾음 |
| 데이터 | IntPhys 2 만 possible/impossible 라벨 있음 (Debug·Main). Physion·GRASP·InfLevel·IntPhys 1·Physics-IQ 영상/코드 못 찾음 |
| GPU 2·3 / 디스크 | 비어 있음 (1 MiB, 0 %) / 24 T 여유 (83 % 사용) |

## 1. VoE surprise [식·config·ckpt 확인]

- token 오차 = 1 − cos(LN(predictor(enc(context))), LN(target_enc(clip))) (`VP/extract.py:258-261`). target 은 encoder 의 복사본 (EMA target 아님, `P/wmreward_bon.py:185`).
- S_c = window·예측 tubelet 별 (공간 token 16×16 평균) 오차의 최댓값, context c = 4·8·12 frame (`VP/voe_bon.py:26`, config `s4f_c4`·`s4f_c8_24`·`s4f_c12`). 클수록 위반.
- VoE = c 마다 rank(−S_c)/n 의 평균. 클수록 타당. **영상 집합 안의 순위라 집합이 바뀌면 값이 바뀜** → detection 에는 voe_bon 의 `scores.csv` 열 s4·s8·s12 (원래 값) 를 쓰는 편이 맞음.
- 입력: 24 fps 로 다시 고름 → 간격 4 (6 fps) → 16 frame window (약 2.5 초), 4 칸 씩 이동, 256×256 (비율 무시). 4 초 = window 3 개. 최댓값이라 영상 길이에 따라 달라짐. v2 는 76 frame (약 3.2 초) 미만이면 실행 전체가 멈춤, pool 모드는 4.0 초 이상 필요.
- ckpt: `ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth` (5,127,726,842 B). 상수 `P/wmreward_bon.py:52`, extract 에 바꾸는 인자 없음.

| 스크립트 | batch | resume | --num_gpus |
|---|---|---|---|
| `VP/extract.py` (GPU) | 있음 (:417, 한 영상의 window 수) | 있음 (npz + sha256, condition.json 불일치 → 종료) | 있음 (:423) |
| `VP/voe_bon.py` (CPU) | 없음 | 없음 (다시 계산) | 없음 |
| `VP/voe_pairs.py` (CPU) | 없음 | 없음 (옛 출력 먼저 지움) | 없음 |
| `VP/table.py` (CPU) | 없음 | 없음 | 없음 |
| `VP/grid.py` (CPU) | 없음 | 있음 (docstring 기준) | 없음 |
| `utils_local/motive/select.py` voe (CPU) | 없음 | 있음 (fingerprint) | 없음 |
| `VP/plugins.py` | 함수 모음 (`voe_surprise` :260) | – | – |

- 출력: extract = 영상마다 npz (`err_<cfg>` [W,P,16,16], `mean_<cfg>`, `pers_<cfg>`, `feat_*`, `n_frames`, `clip_sha` …) + condition.json. voe_bon = CSV `cand_video,voe,s4,s8,s12,video_fp`.
- 새 영상 묶음 (미실행): `set.csv` 에 열 `video`·`cand_video` (같은 상대 경로; basename 중복 금지).
  ```
  python -m utils_local.physical_aware.vjepa_proxy.extract --list set.csv --data_root <VIDROOT> --center_sec 4 --raw_ver v2 --out <ROOT/workdir/…/vjepa_raw_v2> --batch_size 8 --num_gpus N
  python -m utils_local.physical_aware.vjepa_proxy.voe_bon score --cands set.csv --cand_root <VIDROOT> --raw <…/vjepa_raw_v2> --out <scores.csv>
  ```
  `--out` 은 ROOT/workdir 안, 이름 `vjepa_raw_v2`. voe_bon 은 center_sec 4·섭동 없음만 받음. 섭동 (rev·shuffle·freeze·jump) 은 extract `--perts` 에 있으나 voe_bon 이 거부.

## 2. WMReward

- 이식: `P/wmreward_bon.py` (surprise :206, score :262, merge :378), pool 판: `utils_local/motive/wmreward_pool.py`. 공식: `baselines/WMReward` @ f2af537 (`utils.py:722-873`), 출처 `baselines/SOURCE_WMReward.md` (CC BY-NC 4.0).
- surprise = window 마다 1 − mean cos (앞 8 frame → 뒤 8 frame), window 최댓값. 클수록 위반 (표의 wmreward = −surprise).
- 이식 설정 (`SCORER`, 확인): 256², window 16, context 8, stride 4, max, seed 42, 전 frame·native fps, ViT-L.
- 공식 기본은 ViT-g. `build_models` (:161) 가 ViT-L 고정이라 ViT-g 는 ckpt 와 code 둘 다 더 필요.
- batch 는 decode 만 (점수는 영상 하나씩), resume 있음 (jsonl), `--num_gpus`·shard 있음 (두 스크립트 모두). condition 이 5 GB ckpt 를 매번 hash (느린 디스크에서 오래 걸림).
- VoE 와 같은 입력 (가운데 4 초, 24 fps) 비교는 wmreward_pool 이 맞음 (미실행):
  ```
  python -m utils_local.motive.wmreward_pool --pool_list list.csv --video_root <VIDROOT> --out <ROOT/workdir/…/scores.jsonl> --center_sec 4 --fps 24 --batch_size 4 --num_gpus N     # list.csv 열 id,video
  ```
  wmreward_bon score 는 CSV 열 cand_video, prompt_id, slot_seed, cand_k, cand_seed 필요.

## 3. VideoMAE

- score 구현 없음 (`videomae` 문자열, py·sh·md·yaml: utils_local·shells·baselines; 다른 이름이면 놓칠 수 있음).
- 가까운 코드: `utils_local/lora_train/losses/repa.py` :117 `VideoMAEv2B`, :147 `load_videomaev2` (VideoREPA teacher; 학습 loss 용). 공식 teacher: `baselines/VideoREPA/finetune/models/cogvideox_t2v_align/models/ssl/`. EvalCrafter 의 mmaction2 안에도 있으나 이 프로젝트 wrapper 는 쓰지 않음.
- ckpt 는 하나: `ckpt/original_ckpt/baselines/videorepa/teacher/VideoMAEv2/vit_b_k710_dl_from_giant.pth` (173,574,417 B; sha256 이 우리 manifest 와 같음). K710 distill encoder/분류기 → **MAE decoder 가 없어** 복원 오차형 surprise 는 이 ckpt 로 바로 못 함 (pretrain ckpt 필요). 열어 보지 않아 key 는 미확인.
- HF cache·torch hub 에 VideoMAE 없음 (hub 의 tmp 파일 4 개 545–744 MB 는 내용 미확인).

## 4. GEOPHYS (arXiv 2606.20707)

- 못 찾음. `geophys`·`2606.20707` (대소문자 무시): baselines·utils_local·shells·research_log·examples 의 이름·텍스트 (전체 깊이), ckpt 이름 (깊이 8), datasets 이름 (깊이 2), /mnt/aix25201 이름 (깊이 5), 형제 폴더.
- ROOT 에 third_party/ 는 없음 (baselines/ 로 옮겨짐). 텍스트 hit 2 건은 무관 (imagenet lemma, DOVER 영상 이름).
- 보지 않은 곳: workdir·datasets·ckpt 의 파일 내용, ipynb·pdf·yaml 내용, 백업 tar.gz, 다른 사용자 폴더의 내용.

## 5. 데이터

| 데이터 | 상태 | 경로·수·크기 |
|---|---|---|
| IntPhys 2 Main | 있음 | `datasets/IntPhys2/Main` 1,012 mp4 (253 장면 × 4 변형), 1.2 G |
| IntPhys 2 Debug | 있음 | 60 mp4 (15 장면), 33 M |
| IntPhys 2 HeldOut | 영상만 (라벨 비공개) | 344 mp4, 513 M |
| IntPhys 2 짝 묶음 | 있음 | `workdir/_analysis/physical_aware/leading_sgv_intphys2_pairs`: 200 clip (100 장면 × P/I), 4 초, 128 M; `record/intphys2/list.csv` (video,caption,label,scene) |
| Physics-IQ | prompt 만 | `baselines/WMReward/prompts/physics_iq.json` (앞에 `#` 머리말 → json.load 실패), switch-frame 그림 1 장. 영상·benchmark code 못 찾음 |
| Physion·Physion++·GRASP·InfLevel·IntPhys 1·ImpossibleVideos | 못 찾음 | 이름 검색, 아래 범위 |
| VideoPhy-2 train (사람 pc·sa 점수) | 있음 | `datasets/phyco/videophy2_train` 3,343 mp4, 3.0 G (zip 1.5 G 포함); pc 1–5 = 126·457·960·1224·576; possible/impossible 짝 아님 |
| VideoPhy-1 생성 영상 | 있음 (사람 라벨 못 봄) | `examples/assets/videorepa_reference/*/videophy` 1,376 mp4, 508 M |
| PhyGenBench | prompt·code | `baselines/PhyGenBench` |

- IntPhys 2 표본: h264 512×512 60 fps, Main 12.0 초·Debug/HeldOut 10.6 초 (split 마다 한 개만 확인). metadata 열: SceneIndex,name,file_name,game_name,condition,env,type,occluder,Difficulty,Camera. Main type 은 네 종류 253 개씩.
- 라이선스 CC BY-NC 4.0: 평가에만 (ROOT/CLAUDE.md 규칙 3). proxy 실험 shell 주석은 IntPhys 2 제외 (사용자 11-29), voe_pairs.py 는 평가용 짝 시험만 (사용자 11-30).
- loader: `P/sgv_order.py` :52 (`pick --dataset intphys2 --pairs 1`), `P/b1_list.py`, `VP/voe_pairs.py`. 주의: `P/vjepa_feat_scores.py` 의 `probe_ip2` 는 IntPhys 2 짝으로 head 를 학습함 (오염 주의).
- 검색 범위: `/mnt/aix25201/parksol` 깊이 5 (workdir 제외), /mnt/aix25201·/home/aix25201·/mnt/data·/mnt/ai·/data1 등 깊이 3 (이름). /data1·/mnt/aix25202·/mnt/aix25205 는 find 오류로 불완전. 그 밖의 /mnt/aix2* 는 안 봄.

### 이미 있는 IntPhys 2 짝 결과 [확인] (`workdir/_analysis/physical_aware/vjepa_proxy_beats_wmreward/intphys2_pairs/results/intphys2_pairs.md`, 100 짝)

| score | 정확도 | 양쪽 p |
|---|---:|---:|
| Full VJS | 0.510 | 0.920 |
| WMReward | 0.510 | 0.920 |
| VoE | 0.460 | 0.480 |
| VoE c4 / c8 / c12 | 0.480 / 0.440 / 0.430 | 0.764 / 0.271 / 0.193 |
| VideoPhy PC | 0.510 | 0.915 |

모두 우연 (0.5) 과 구별되지 않음. 원래 10–12 초 영상의 가운데 4 초만 쓴 결과라, 위반 장면이 그 밖에 있을 수 있음 (추론, 확인 안 함).

## 6. helper·리뷰·lock [확인]

- `utils_local/common/multi_gpu.py` 있음: `MG.add_args(ap)` (`--num_gpus`, 기본 1 또는 env NUM_GPUS), `MG.run_on_gpus(module, argv, N, log_dir, done_fn, total)`. CUDA_VISIBLE_DEVICES 앞 N 장, 항목 k → GPU k % N, N > 보이는 GPU → exit 2, N 을 바꿔 이어 하기는 docstring 이 된다고 적음 (실행 확인 안 함). 합치기 (merge) 는 도구마다 구현. shell 판: `shells/offline/common/multi_gpu.sh` `run_sharded` (GPUS, SHARD_LOG_DIR/RECORD_DIR, GPU_LOCK_FMT).
- `shells/check/codex_review.sh` 는 **없음**. 실제: `shells/others/check/codex_review.sh`. `TOPIC=<topic> [NAME= MODEL= EFFORT=] bash shells/others/check/codex_review.sh <파일…>` → `research_log/<topic>/review/<NAME>.md`. 기본 gpt-6.1-terra ultra, 읽기 전용, `DRY_RUN=1` 있음.
  - 이 서버: `~/miniconda3/envs/codex_cli/bin` 에 codex (PATH 에 넣어야 함). ROOT 가 git 이 아니라 `--skip-git-repo-check` wrapper, `</dev/null` 필요 (이전 기록; 이번에 실행 안 함).
- lock: `workdir/online/_locks/a6000_gpu<n>.lock` (gpu1·2·3 파일 있음, 조사 때 아무도 쥐지 않음; `flock -n` 으로 잠깐 확인). shell 이 `flock -n` 으로 잡음.
- GPU 실행 전: `bash shells/others/check/check_layout.sh` + Codex 2 round (CLAUDE.md).

## 7. 서버 상태 (2026-12-02 04:33:56 UTC) [확인]

- GPU 2: 1 MiB, 0 %. GPU 3: 1 MiB, 0 %. 04:28:57 의 `nvidia-smi -i 2,3` 에 프로세스 없음.
- `/mnt` (NFS): 147 T 중 116 T 사용, 24 T 여유 (83 %). 개인 quota 는 확인 안 함.

## 미확인

- npz·점수 실제 출력, VRAM·시간, 환경 import, ckpt 로드.
- VP/table.py :172 이후, grid.py·phyprobe_score.py 본문, motive/select.py 나머지.
