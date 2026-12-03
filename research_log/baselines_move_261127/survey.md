# third_party → baselines 경로 조사 (2026-11-27)

목표: 공식 repo 를 `utils_local/third_party/<repo>` 에서 `ROOT/baselines/<repo>` (1 단계), 뒤에 `vd_jepa/baselines/<repo>` (ROOT 옆, 2 단계) 로 옮겨도 code 가 돌고 옛 결과에서 이어 가게.
해석 순서 (python `utils_local/common/baselines.py`, shell `shells/others/_paths.sh` 의 `baseline_dir`):
`BASELINES_ROOT/<repo>` (env 가 있으면 그대로) > `ROOT/baselines/<repo>` > `ROOT/../baselines/<repo>` > `ROOT/utils_local/third_party/<repo>` (지금 자리; 아무 데도 없으면 이 경로).

## 0. 지금 돌고 있는 작업 (06:00 UTC, nvidia-smi·ps 로 본 것만)
| GPU | pid | 명령 | 쓰는 파일 |
|---|---|---|---|
| 2 | 299346 (bash), 300097 (bash, stage), 300096 timeout, 300101 python | `GPU=2 bash shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh` → `python -m utils_local.jepa_score.measure … record/openvid/vjs` | 진입 shell (bash fd 255 로 열려 있음, 줄 단위로 읽음). source 끝난 것: `shells/others/_exp.sh`, `_common.sh` (+`_runtime_env.sh`), `shells/online/physical_aware/_cfg.sh`, `shells/others/_paths.sh`, `shells/others/physical_aware/leading_sgv_body.sh` (+`_todo.sh`, `_stage.sh`). 뒤에 import 할 python: `utils_local.physical_aware.sgv_order` (+`jepa_score.sv_trunc`), `utils_local.physbench.videophy_eval` (videophy 단계; **third_party 경로 상수 있음**), `utils_local.jepa_score.measure` (intphys2) |
| 3 | – | 비어 있음 (1 MiB). base arm 은 이미 끝남 | – |
| 4, 5 | 2018745, 2018752 | 다른 사용자 (`/mnt/aix25204/…/e2_train.py`, env drift-e0) | 무관 |

→ `videophy_eval.py` 는 고치지 않고 `pending/videophy_eval.py.diff` 로 둠. `_paths.sh` 는 job 이 source 를 끝냈고 (bash 는 source 파일을 통째로 읽음; `/proc/<pid>/fd` 에 열린 것은 진입 shell 하나뿐) 뒤에 다시 source 하지 않으므로 새 inode 로 바꿔 씀 (tmp → mv).

## 1. repo 와 자리
`utils_local/third_party/` = `VideoREPA` (aHapBean @ 8d581dc), `PhysVid`, `PhyGenBench` (OpenGVLab @ f8642cb), `WMReward` (f2af537, submodule vjepa2), `SOURCE_*.md` 5 개 (`SOURCE_Open-PhyGDPO.md` 는 문서만, repo 폴더 없음). `ROOT/baselines`, `vd_jepa/baselines` 는 아직 없음. ROOT 안팎에 third_party 를 가리키는 symlink 없음 (find 로 확인; workdir 도).

## 2. 경로를 쓰는 곳 (주석·문서는 끝에)
### python (경로 상수)
| file:line | 쓰임 |
|---|---|
| utils_local/physbench/vrepa_gen.py:38 | `OFFICIAL = ROOT/utils_local/third_party/VideoREPA/inference` (sys.path, videophy.txt 기본값, official_code sha) |
| utils_local/physbench/phygenbench_eval.py:35 | `OFFICIAL = …/PhyGenBench` (`--official` 기본값, 작업공간 복사, tree_id) |
| utils_local/physbench/videophy_eval.py:34 | `TP = …/VideoREPA/evaluation` (공식 평가 script 실행) — **in use, pending** |
| utils_local/physbench/make_prompt_sets.py:22-23 | VideoPhy-2 csv, PhyGenBench prompts.json |
| utils_local/physical_aware/physvid_gen.py:27 | `OFFICIAL = …/PhysVid` (sys.path, 공식 negative prompt, 조건 sha) |
| utils_local/physical_aware/wmreward_bon.py:48 | `WM_ROOT = …/WMReward` (`--wm_root` 기본값, git head 기록) |
### shell (`${ROOT}/utils_local/third_party/<repo>…` 또는 상대 `utils_local/third_party/…`)
| file:line | 쓰임 |
|---|---|
| shells/online/exp_add/vjs_phy/_rank_corr_stage.sh:22, _gen_rank_stage.sh:23 | `B20_PROMPT_SRC` 기본 = VideoREPA videophy.txt |
| shells/online/exp_main/phy_aware/vjs/ours/vjs_triplets_agree_pc.sh:20 | 같음 |
| …/vjs/ours/vjs_bon_matches_wmreward_bon.sh:25, …_100prompt_fullcfg.sh:27 | `B24_PROMPT_SRC` 기본 |
| …/vjs/ours/vjs_infonce_lora_improves_phys.sh:80 (+ `.new_layout`:79) | `REF_CSV` = VideoREPA videophy/reference.csv |
| …/vjs/ours/vjs_dpo_lora_improves_phys.sh:37 (online), offline:34 | `B12_EXTRA_SRC` 기본 (상대 경로; `_paths.sh` 를 그 뒤에 source → 앞에서 source 하게 고침) |
| …/vjs/baselines/videorepa_official_reproduces_videophy2.sh:21 | `OFF=` 상대 경로 (inference/videophy2.csv) |
| …/vjs/baselines/lora_ranks_hold_on_ref_benches.sh:135 | B19 `EVAL_ID` 의 `code_fp` 대상 (PhyGenEval, PhyGenBench, VideoREPA/evaluation) — 지문 (§3) |
| shells/offline/physical_aware/_cfg.sh:86 | `B14_PROMPTS` 기본 (자기 자리에서 ROOT 계산; `_paths.sh` 를 source 하지 않음 → 그 줄에서 source) |
| shells/offline/exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh:14 | `B15_PROMPTS` (`${_R}` 기준) |
| shells/offline/exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh:70 | `EP` (B16 평가 prompt) |
| shells/others/check/setup_physvid_env.sh:10 | `SRC` = PhysVid (requirements.txt) — 공통 파일을 source 하지 않음 → `_paths.sh` source |
| shells/others/check/preflight_official.sh:128,131,132 | ROOT 기준 상대 경로 점검 (`nl`, `chk`) — `_paths.sh` source 후 상대 경로로 |
| shells/others/physical_aware/_make_table.sh:30 | `REF` 기본 (reference.csv) |
| …/_front_wan.sh:32, _front_cogvideox.sh:47-48, vjs_guidance.sh:19, physvid.sh:22, cog_method.sh:19 | VideoPhy prompt 파일 |
| …/vjs_dpo_lora_body.sh:46, lora_loss_arms_body.sh:51, vjs_pair_verdict_body.sh:24, vjs_triplet_pref_body.sh:45, wmreward_bon_body.sh:26 | `EP` 기본 |
| …/gen_rank_corr_body.sh:21, wmreward_bon_body.sh:37, vjs_bon_body.sh:28, proxy_pc_spearman_body.sh:30 | `WM` = WMReward |
### 시험
| file:line | 쓰임 |
|---|---|
| utils_local/check/tests/lora_train/test_b9_wd_layout.py:76 | DRY_RUN env 의 `EP=` 문자열 (가짜 env; 실제 파일 안 읽음) → 그대로 |
| …/lora_train/test_closed_network_fixes.py:116 | PhysVid attention.py 실제 파일 읽음 → resolver |
| …/physbench/test_b16_layout_guards.py:104 | videophy.txt 실제 파일 → resolver |
| …/physical_aware/test_vjs_guidance.py:350,363 | videophy.txt 실제 파일 → resolver |
| …/physical_aware/test_videorepa_official_shell.py:20,31 | DRY_RUN 출력 문자열 대조 (`third_party/VideoREPA/inference/videophy.txt`) + 실제 파일 → resolver |
| …/test_check_bench_protocol.py:50,61 | 가짜 log 문자열 → 그대로 |
### 주석·문서 (동작 없음)
README.md:23, utils_local/lora_train/{cogvideox.py:3, losses/repa.py:3}, physbench/{vrepa_gen.py:3, phygenbench_eval.py:3, make_prompt_sets.py:6-7, videophy_eval.py:3}, physical_aware/{b5_metrics.py:12-14 (다른 project), physvid_gen.py:1, sgv_order.py:10, wmreward_bon.py:4, vjs_triplet_pref.py:4}, check/{ckpt_manifest.json:50, ckpt_needs.json:30 (note), rename_shells_261120.py (11-20 옮기기 도구; 대상이 `ROOT/third_party` 라 이번 계획과 다름, 고치지 않음)}, shells/others/physical_aware/{vjs_bon_body.sh:3, videorepa_official_body.sh:13}, shells/online/…/vjs_bon_matches_wmreward_bon.sh:7, examples/assets/**/SOURCE.md. → README 한 줄만 고치고 나머지는 출처 기록이라 둠.

## 3. 지문·resume key
| 자리 | 경로가 들어가나 | 처리 |
|---|---|---|
| vrepa_gen `wrapper_sha` (자기 파일 sha) | 경로 상수 줄이 파일 안 → 옮길 때 고치면 바뀜 | resolver 로 바꾸면 파일에 경로가 없어 **옮겨도 그대로**. 이번 수정으로 한 번 바뀜 — 그러나 workdir 의 gen_conf.json 11 개 (a1afab…·dd4f9e…) 는 이미 지금 파일 (864321…) 과 달라 원래 이어 갈 수 없던 것 (옛 main_results 배치) |
| vrepa_gen `official_code`, `prompt_src` | 내용 sha | 그대로 |
| phygenbench_eval `wrapper`, `official` (tree_id = 상대 경로+내용) | wrapper 는 위와 같음 | 같음. 이 서버에 `phygenbench_fingerprint.json` 없음 |
| B19 `EVAL_ID` `code_fp` | `sha256sum` 출력에 `utils_local/third_party/…` 경로 글이 들어감 | `code_fp` 가 각 파일 경로를 `baseline_rel` 로 옛 꼴 (`utils_local/third_party/<repo>/…`) 로 바꿔 hash → 어느 자리에서도 지금과 같은 값 (내용이 같으면). 이 서버에 B19 `run_id.txt` 없음. 단 `EVAL_ID` 는 videophy_eval·phygenbench_eval 내용도 hash 하므로 그 파일을 고치는 순간 값이 바뀜 (경로와 무관) |
| videophy_eval record 지문 | 평가기 ckpt·영상 | 무관 |
| physvid_gen 조건, wmreward_bon 조건 (git head), vjs_triplet_pref `exclude_sha`, shell COND_TXT·stage sig (`fsha`) | 내용 sha 만 | 그대로 |
| vjs_triplet_pref `prompts_source.json` 의 `exclude` (상대 경로) | 기록만, 대조 안 함 | 그대로 |
workdir·ckpt/lora_ckpt 의 작은 기록 파일 전부 grep: `third_party` 가 든 것은 위 `prompts_source.json` 1 개 + `sgv_order.json` 2 개 (docstring) 뿐 → 옮겨도 멈출 resume key 없음.
