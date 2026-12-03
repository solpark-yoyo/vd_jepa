# batch inference · 4×H100 shard — 손댈 파일 (2026-11-27, [closed server] code update thread)

## 새로 만듦
| 파일 | 내용 |
|---|---|
| `utils_local/common/shard.py` | `add_shard_args(ap)` (`--shard_id`/`--num_shards`, 기본값 = env `SHARD_ID`/`NUM_SHARDS`), `shard_items(items, i, n)` (i % n, 원래 순서), `part_path(out, i, n)` (shard 마다 `<name>.s<i>of<n><ext>`), `merge_jsonl(...)` (shard 조각 → 하나, 빠진 id 가 있으면 실패), `progress(...)` (tqdm → stderr, 비-tty 면 mininterval 10 s·dynamic_ncols 끔), CLI `merge_jsonl` · `check_files` |
| `shells/offline/common/multi_gpu.sh` | source 전용. `GPUS` (기본 0,1,2,3). `run_sharded <cmd…>`: GPU 마다 하나씩 뒤에서 (`CUDA_VISIBLE_DEVICES`·`SHARD_ID`·`NUM_SHARDS` export), log `${SHARD_LOG_DIR:-record/log}/shard_<i>.log`, 모두 기다림, 실패한 shard 이름과 non-zero, 부모를 죽이면 shard process group 전부 종료, 끝에 shard 마다 done/total 한 줄 |
| `utils_local/check/tests/common/test_shard.py`, `test_multi_gpu.py` | 시험 (CPU): shard 나눔·merge 완결성·tqdm initial, run_sharded 성공·실패·kill, 중단 후 재개 = 한 번에 끝까지 |

## 고침 (바로)
| 파일 | 내용 |
|---|---|
| `utils_local/jepa_reward/gen.py` | (b) DPO/GRPO 평가 생성·B24 후보 생성이 씀. shard 인자 + 자기 shard 만 생성, tqdm (total = shard 항목, initial = 이미 끝난 것), shard 가 함께 쓰는 파일 (gen_conf·list·emb tmp) 을 겹치지 않게, gen_log 는 shard 마다. 인자 없으면 지금과 같은 동작 |
| `utils_local/physical_aware/b5_metrics.py` | (a) u_mag 등 PGML 지표. shard 인자 + shard 마다 jsonl 조각, `--merge` 로 하나로 (완결성 확인), tqdm, condition.json tmp 이름 겹침 없앰 |

## 고침 → pending diff (GPU2 leading sgv n100 이 뒤에 import; job 끝난 뒤 적용)
| 파일 | 내용 |
|---|---|
| `utils_local/jepa_score/measure.py` | shard 는 이미 있음 → 기본값을 env `SHARD_ID`/`NUM_SHARDS` 에서, tqdm, shard 조각 merge 는 shard.py 로 |
| `utils_local/physbench/videophy_eval.py` | shard 인자 (영상 목록 i % n) + shard 마다 record 조각·merge, tqdm (공식 script 는 batch 단위로 부름) |
→ `research_log/batch_infer_261127/pending/*.diff`

## 안 고침
- main-table thread 소유: `vjs_bon_body.sh`, `b24_bon.py`, `b24_par.py`, `wmreward_bon.py`, `…_100prompt_fullcfg.sh`.
- 공용: `utils_local/common/video_out.py` (gen·physvid·vjs_guidance·b24 가 씀) — 읽기만.
- `_stage.sh`·`_exp.sh`: shell 이라 tqdm 대상 아님 (진행 표시는 각 python 의 tqdm 이 stage log 로 감). 고칠 것 생기면 먼저 알림.

## 갱신 (07:07 UTC) — GPU2 leading sgv job 이 끝나 pending 을 적용함 + leading-sgv thread 지적 추가
- 적용: `utils_local/physbench/videophy_eval.py` (baselines resolver → batch shard 순서), `utils_local/jepa_score/measure.py` (diff 는 `pending/applied_261127/`).
- 진행 표시는 기존 `utils_local/common/progress.py` (`pbar`) 를 씀 — `shard.progress` 는 그것을 부르는 얇은 함수 (새 tqdm 설정 없음).
- 추가로 고칠 파일:
  | 파일 | 내용 |
  |---|---|
  | `utils_local/jepa_score/measure.py` | 항목 완료 = 유한 점수 + (save_sv/save_emb 이면) sv·emb 파일; `--limit` 음수 거부; source.json 의 상대 경로는 ROOT 기준; shard 동시 실행 lock 확인 |
  | `shells/others/physical_aware/_todo.sh`, `_stage.sh` | lock 을 먼저 잡고 log 쓰기; GPU_LOCK·cache 기본값을 env 로 덮을 수 있게 (online 기본은 그대로) |
  | `shells/others/physical_aware/proxy_pc_spearman_body.sh` | `workdir/_locks/leading_sgv_code.lock` 공유 lock |

## 갱신 (07:30 UTC) — `--num_gpus N` (모든 실험; main·aux·idea 공통)
### `utils_local/common/multi_gpu.py` 인터페이스 (다른 thread 가 그대로 부르면 됨)
- `MG.add_args(ap)` → `--num_gpus N` (기본 = env `NUM_GPUS` 또는 1). shell 은 `NUM_GPUS=4` export 또는 `--num_gpus 4`.
- `MG.check_num_gpus(n)` → `CUDA_VISIBLE_DEVICES` 의 앞 n 장 (없으면 torch 가 보는 0..n-1); 모자라면 exit 2.
- `MG.run_on_gpus(module, argv, n, log_dir, done_fn=None, total=None, desc="")` → 같은 모듈을 GPU 마다 worker 로 (`--num_gpus 1 --shard_id i --num_shards n`,
  env `CUDA_VISIBLE_DEVICES=<그 GPU>`·`SHARD_ID`·`NUM_SHARDS`), 각 log `<log_dir>/shard_<i>.log`, 부모 tqdm 하나 (`done_fn()` 을 5 초마다).
  반환 0 / 첫 실패 rc / 130 (신호: worker process group 전부 TERM; 부모 KILL → worker PDEATHSIG TERM).
- `MG.child_argv(argv, i, n)`, `MG.strip_args(argv)` (부모가 자기 process 에서 merge 를 부를 때).
- 도구 쪽 할 일: worker 는 `SH.shard_items(items, shard_id, num_shards)` 만 처리하고 shard 조각 (`SH.part_path`) 에 씀, 부모는 끝나면 N = 1 과
  같은 이름으로 합침 (`SH.merge_jsonl(..., remove_parts=True)` 또는 도구의 merge). 이어 하기는 모든 N 의 조각 (`SH.part_paths(out)`) 을 봄.
- 계약: `--batch_size` 는 GPU 당, 항목 seed 는 항목에만, N=1 경로는 그대로, N>보이는 GPU → exit 2.
### 연결한 도구
| 도구 | worker 출력 → 부모 합침 |
|---|---|
| `jepa_reward/gen.py` (main 생성·B24 후보·DPO/GRPO 평가 생성 공통) | 항목 파일 (mp4·latent) 그대로, `gen_log.s*of*.csv` → `gen_log.csv` |
| `jepa_score/measure.py` | `scores_s*of*.jsonl`·`timing_s*of*.csv` → `scores.jsonl`·`timing.csv` (`merge_shard_files`; 살아 있는 shard 는 건드리지 않음) |
| `physbench/videophy_eval.py` | `record/shard_s*of*/` → main record csv (평가기 ckpt·공식 code·영상 지문 같을 때만) → 집계 → shard 폴더 지움 |
| `physical_aware/b5_metrics.py` (u_mag 등) | `metrics.s*of*.jsonl` → `metrics.jsonl` (조건·영상 지문 확인) |
- shell: 각 몸통의 python 호출은 그대로, env `NUM_GPUS` 로 켬 (B24 는 main-table thread 가 자기 파일에서 넘김). `run_sharded` (multi_gpu.sh) 는 남겨 둠.
- H100 확인: `shells/others/check/batch_n_matches_batch1.sh` (num_gpus 1·batch 1 대 num_gpus N·batch N, gen·VJS·b5·VideoPhy).
