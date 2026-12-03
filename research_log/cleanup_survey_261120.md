# vd_jepa 정리 조사 (2026-11-20, 읽기 전용)

결론: 판은 `ori_vd_jepa_0` 하나뿐. 바로 지워도 되는 것은 약 27 MB (cache·smoke 출력). 크기가 큰 시험 LoRA 3.6 GB 는 manifest·문서가 참조하므로 확인 필요. 가장 큰 문제는 workdir 가 옛 구조 그대로 (3.4 GB 이동 전) 인데 shell 일부는 이미 새 자리 (`workdir/_analysis/…`) 를 읽는다는 점.

조사 시점에 돌고 있던 것: `shells/online/physical_aware/run_B20.sh` (pid 2390107, GPU 9.9 GB, 출력 `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/_runs/physical_aware/B20/`), tmux `aris_watchdog`. B20 이 쓰는 파일 (`run_B20.sh`, `others/physical_aware/{B20,_b20_frame,_stage}.sh`, `jepa_score/measure.py`, `workdir/online/exp_main/`) 은 이 실행이 끝날 때까지 손대지 않는다.
참고: `vd_jepa/_smoke_261118` (조사 시작 때 665 MB) 를 04:36Z 에 다른 작업이 지우고 있었다 (지금 64 KB). 내가 지운 것이 아님.

## 1. 구조·크기
| 경로 | 크기 |
|---|---|
| ori_vd_jepa_0/ckpt | 258G (original 236G, lora 23G) |
| datasets | 31G |
| env | 30G (h100_full 30G, ddiff 126M) |
| workdir | 3.4G |
| utils_local | 535M (third_party 529M) |
| examples | 516M |
| research_log | 75M |
| shells | 2.0M (sh 332 개) |
| vd_jepa/_backup_261116_code.tar.gz | 40K (34 항목, 11-16 code 백업) |
| vd_jepa/{in,out,upload}.sh | 하드링크 2 (다른 곳과 공유) |

## 2. 판
- `ori_vd_jepa_1` 등 다른 판 없음. diff 생략.

## 3. 안 쓰는 code (utils_local, third_party·tests 제외 .py 179 개)
| 경로 | 근거 | 제안 |
|---|---|---|
| utils_local/physical_aware/compare_side.py | shells·py·md 어디서도 이름 안 나옴 (11-16) | 그대로 (손으로 쓰는 보기 도구) 또는 check 로 |
| utils_local/check/bin_to_safetensors.py | tests/physbench/test_b8.py·ckpt_structure md 만 | 그대로 (1회용 변환, check 안이라 규칙 맞음) |
| utils_local/jepa_score_imagenet64/make_imagenet64_npz.py | test_score.py 만 | 그대로 (data 만드는 1회용) |
| shells/common/physical_aware/B_pending.sh | README 가 "옛 자리 (안 씀)" | 지움 후보 |

## 4. 중복
| 경로 | 근거 | 제안 |
|---|---|---|
| shells/check/*.sh (13), shells/common/physical_aware/*.sh (22), shells/exp_main/** (17) | 52 개 모두 `전달 script` 한 줄 (본체 shells/others/…) | 그대로 (참조: `shells/check/` 27 파일, `shells/common/` 37 파일, CLAUDE.md 가 shells/check 경로로 안내). 합치려면 참조를 먼저 고쳐야 함 |
| shells/{online,offline}/exp_add/physical_aware/run_*.sh (31) | 앞단 1 줄 exec → `{online,offline}/physical_aware/run_*.sh` | 그대로 (LAYOUT_261118 의 의도된 앞단) |
| shells/online/physical_aware/run_B18.sh.new_layout | run_B18.sh 와 sha256 같음 | 지움 |
| shells/others/_common.sh | 3 줄 전달 (others/check 용) | 그대로 |
| jepa_score vs jepa_score_imagenet64 | 이름만 같은 vjepa2_score·measure·videos·imagenet64 .py, sha 다름 | 그대로 (README: v1.4 에 imagenet64 없음) |
| phygen_stubs 안 빈 stub 7 개 sha 같음 | 의도된 stub | 그대로 |

## 5. 남은 것
| 경로 | 크기 | 제안 |
|---|---|---|
| __pycache__ 32 폴더 (third_party 제외) | 3.9M | 지움 |
| .pytest_cache | 72K | 지움 |
| /tmp/pytest-of-geonsoo (ROOT 밖) | 127M | 지움 |
| 빈 폴더: shells/others/common, workdir/_tmp, ckpt/…/VideoMAEv2/_hf/distill, workdir 안 빈 results/eval·gen 폴더 16 | 0 | shells/others/common·workdir/_tmp 지움, workdir 안 것은 resume 자리라 그대로 |
| research_log/physical_aware/B9_lora_moved_old_r1.txt | 작음 | 그대로 (이동 기록) |
| workdir/run.pid (11-18 의 끝난 pid 5 줄) | 1.4K | 그대로 (shell 이 append) |
| symlink: ROOT 밖을 가리키는 것 4 개 모두 깨짐 (utils_local/third_party/Open-PhyGDPO/{PhyAugPipe/collect_train_data,PhyAugPipe/T2V_data,DiffSynth-Studio/results,DiffSynth-Studio/models/train} → /fsx-project·/data/home…) | 0 | 그대로 (upstream repo 그대로) 또는 지움; CLAUDE.md "ROOT 밖 symlink 없음" 과 어긋남 |
| research_log 의 *.log (image_smoke·fetch·harness) | 0.2M | 그대로 (기록) |

## 6. 규칙 어긋남
(a) 폴더 이름 박힘: `shells/online/physical_aware/adhoc/{b3_pgml,b2c_vp10,b9_eval_first,b3_metrics}.sh` 가 `ROOT=/home/…/vd_jepa/ori_vd_jepa_0` 절대 경로. 제안: `_common.sh` 로 ROOT 찾기로 바꾸거나 adhoc 폴더째 정리. (나머지 `ParkSol/ori_vd_jepa` 는 HF repo 이름이라 문제 아님.)
(b) check 밖의 확인용: `shells/{online,online/exp_add}/physical_aware/run_B16_smoke.sh`, `shells/offline/main_results/run_B16_memtest.sh`, `shells/offline/main_results/physical_aware/preflight_official.sh`, `shells/others/physical_aware/{_smoke_env,_gpu_pool}.sh`. 제안: smoke·memtest·preflight 는 others/check 로 옮김 후보 (`_smoke_env`·`_gpu_pool` 은 몸통이 source 하는 helper 라 그대로).
(c) 출력 경로:
- workdir 가 아직 옛 구조: `workdir/online/physical_aware/` 3.2G, `main_results/` 145M, `exp_add/` 17M, `exp_main/` 7.3M, `jepa_score/` 15M. 새 구조는 `workdir/online/exp_main/` (14M, B20) 만. `migrate_workdir_261119.sh` 미실행으로 보임.
- 그런데 `shells/online/physical_aware/_cfg.sh:42` (B6_EXTRA_B1), `run_B7.sh:25`, `shells/offline/physical_aware/run_B7.sh:26` 은 `workdir/_analysis/physical_aware/B1…` 를 읽음 → 그 폴더 없음 (B6·B7 다시 돌리면 입력을 못 찾음). 제안: 이동 먼저.
- `shells/others/physical_aware/B26.sh:19`, `B15.sh:29` 는 옛 자리 `workdir/${MODE}/physical_aware/…` 를 직접 적음 (주석상 의도된 fallback).
- `run.pid` 를 `${ROOT}/workdir/run.pid` 로 직접 적는 shell 4 (run_B16 ×2, run_B18, run_B19, B15) — _paths.sh 밖 조립.
(d) 문서:
- README.md (11-16): shells/exp_main·shells/check 를 본체처럼 안내, utils_local 의 lora_train·physbench·jepa_reward·common·third_party 없음, workdir 설명 옛 것. 제안: 고침.
- shells/README.md: 몸통 = `shells/common/physical_aware/`, 결과 = `workdir/<MODE>/physical_aware/<ID>/` 로 적힘 (지금 본체는 others/, 결과는 새 구조). B11~B19 표 없음. 제안: 고침.
- CLAUDE.md: "workdir 새 구조 code 적용 완료" 인데 옛 결과는 아직 안 옮김; "ROOT 밖 symlink 없음" 과 third_party 깨진 link 4 개.
(e) ckpt_structure_261116.md: 본 표의 MISSING 8 줄은 모두 "갱신 기록" 안 옛 자리라 문제 아님. 실제에 있는데 md 에 없는 것: `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/ours_trans_loss/`, `lora_ckpt/ours/CogVideoX-5b/vjs_rw/`. `ckpt_structure_261106.md` 는 옛 판 (6.0G 시절) — 그대로 (기록).

## 7. 시험 산출물 (지울 후보)
시험 code 자체 (utils_local/check/tests/*.py, shells/check·others/check/*.sh) 는 그대로 둔다.

지울 후보 (참조는 만든 shell·경로 helper 뿐):
| 경로 | 크기 | 날짜 | 만든 것 | 참조 |
|---|---|---|---|---|
| workdir/exp_add/physical_aware/B16_smoke/ | 17M (51 파일) | 11-17 | run_B16_smoke.sh | run_B16_smoke.sh·_paths.sh·wd_layout.py·migrate_workdir_261118.py (경로 조립뿐) |
| workdir/online/physical_aware/B19/record/_smoke/ | 6.0M (315 파일) | 11-18 | run_B19.sh SMOKE | B19 shell 의 _smoke 분기뿐 |
| __pycache__ 32 + .pytest_cache | 4.0M | – | python·pytest | 없음 |
| /tmp/pytest-of-geonsoo | 127M | – | pytest tmp_path | 없음 (ROOT 밖) |
| workdir/_tmp (빈 폴더) | 0 | 11-18 | – | 없음 |
| shells/online/physical_aware/run_B18.sh.new_layout | 30K | 11-19 | 손 사본 | 없음 |

확인 필요 (참조되거나 메인 결과일 수 있음):
| 경로 | 크기 | 날짜 | 만든 것 | 이유 |
|---|---|---|---|---|
| ckpt/lora_ckpt/ours/CogVideoX-5b/base/B16_smoke/… (steps3 clips2) | 2.0G | 11-17 | run_B16_smoke.sh | ckpt_structure md 에 3 번 적힘 → 지우면 md 갱신 필요 |
| ckpt/lora_ckpt/{ours/Wan2.2…/base, ours/Wan2.2…/aprx_vjs_loss, baselines/videorepa/Wan2.2…}/B9/*steps3_clips2* (seed=0_old_r1 포함) | 1.58G (old_r1 1.30G + t8d291efd 277M) | 11-17 | B9 online 시험 (3 step) | ckpt_manifest.json·migrate plan 참조, old_r1 은 "사용자 결정: 지우지 않음" |
| workdir/online/physical_aware/B9/gen…_eval2x1_…clips2_steps3_seed0, …_eval8x1_…_h09ccf84a | 37M | 11-17 | B9 시험 | migrate_workdir_261118 plan 참조 |
| workdir/exp_main/physical_aware/online/B1/B1_scores/Debug_T=8_fps=4 | 164K | 11-16 | B1 SPLIT=Debug 시험 | LOOP_RESULTS.md·migrate plan 참조 |
| workdir/jepa_score/imagenet64=val/…/T=1/n_per_class=0_limit=100 | 7.2M | 11-06 | imagenet64 01_measure (limit=100) | 유일한 imagenet64 결과 |
| workdir/jepa_score/videos=pilot_clips/… (T=2/4/8/16, batch2, chunk16, tf=*) | 15M 안 | 11-14 | run_check.sh (M0 의 T sweep·batch·변형 비교) | M0 판정 근거일 수 있음 |
| research_log/physical_aware/image_smoke_phyvd_v1_261118/ | 164K | 11-18 | image smoke 보고 | 기록 — 그대로 권장 |

## 숫자 요약
- code: shell 332, python 179 (third_party 제외). 전달 stub 52 + 앞단 31.
- 바로 지울 후보: 약 27M (ROOT 안) + 127M (/tmp) — 파일 약 400 개 + __pycache__ 32 폴더.
- 확인 필요: 약 3.6G (대부분 시험 LoRA 3.58G).
- 옛 구조 workdir (이동 대상, 지우지 않음): 3.4G.

## 삭제 기록 11-20 (사용자 선택 "A 지우고 C 진행", 지우기 직전 크기·날짜 다시 확인, 조사 때와 같음)
| 경로 | bytes | 파일 | 날짜 |
|---|---|---|---|
| workdir/exp_add/physical_aware/B16_smoke | 16801234 | 51 | 2026-11-17 16:11 |
| workdir/online/physical_aware/B19/record/_smoke | 5503124 | 315 | 2026-11-18 13:43 |
| .pytest_cache | 57633 | 5 | 2026-11-17 02:53 |
| /tmp/pytest-of-geonsoo | 128772573 | 1066 | 2026-11-16 15:02 |
| shells/others/common | 4096 | 0 | 2026-11-18 12:01 |
| workdir/_tmp | 4096 | 0 | 2026-11-18 23:32 |
| shells/online/physical_aware/run_B18.sh.new_layout | 30660 | 1 | 2026-11-19 13:44 |
| shells/common/physical_aware/B_pending.sh | 283 | 1 | 2026-11-18 13:24 |
| __pycache__ 32 폴더 (third_party 제외) | 3632748 | – | – |

- run_B18.sh.new_layout: 지우기 직전 sha256 이 run_B18.sh 와 같음 (26f799ec9afe…).
- B_pending.sh (전달 stub, 본체 shells/others/physical_aware/B_pending.sh 는 남김): code 참조 0, shells/README.md 의 "옛 자리 (안 씀)" 언급만.
- __pycache__ 목록:
  - ./utils_local/jepa_score_imagenet64/__pycache__
  - ./utils_local/common/__pycache__
  - ./utils_local/__pycache__
  - ./utils_local/lora_train/losses/__pycache__
  - ./utils_local/lora_train/__pycache__
  - ./utils_local/physical_aware/__pycache__
  - ./utils_local/physbench/__pycache__
  - ./utils_local/physbench/phygen_stubs/t2v/llava/__pycache__
  - ./utils_local/physbench/phygen_stubs/t2v/llava/model/__pycache__
  - ./utils_local/physbench/phygen_stubs/t2v/__pycache__
  - ./utils_local/physbench/phygen_stubs/t2v/pytorchvideo/__pycache__
  - ./utils_local/physbench/phygen_stubs/t2v/pytorchvideo/data/__pycache__
  - ./utils_local/physbench/phygen_stubs/fa/flash_attn/ops/__pycache__
  - ./utils_local/physbench/phygen_stubs/fa/flash_attn/__pycache__
  - ./utils_local/physbench/phygen_stubs/fa/flash_attn/modules/__pycache__
  - ./utils_local/jepa_reward/__pycache__
  - ./utils_local/check/tests/jepa_score_imagenet64/__pycache__
  - ./utils_local/check/tests/common/__pycache__
  - ./utils_local/check/tests/__pycache__
  - ./utils_local/check/tests/lora_train/__pycache__
  - ./utils_local/check/tests/physical_aware/__pycache__
  - ./utils_local/check/tests/physbench/__pycache__
  - ./utils_local/check/tests/jepa_reward/__pycache__
  - ./utils_local/check/tests/jepa_score/__pycache__
  - ./utils_local/check/__pycache__
  - ./utils_local/jepa_score/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/model/multimodal_encoder/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/model/multimodal_projector/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/model/language_model/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/model/__pycache__
  - ./workdir/online/physical_aware/B19/record/_smoke/record/smoke2/phygenbench/ws/b006_022d43fb3c85/PhyGenBench/PhyGenEval/multi/LLaVA-NeXT-interleave_inference/llava/model/multimodal_resampler/__pycache__

- 정정 (11-20 13:50 KST): `shells/online/physical_aware/run_B18.sh.new_layout` 은 조사 때 참조 0 으로 잘못 봤다. pytest 3 파일 (`tests/common/test_lora_data_layout_261119.py`, `tests/common/test_video_out.py`, `tests/physbench/test_b16_layout_guards.py`) 과 `shells/others/physical_aware/_front_wan.sh` (run_B18.sh 에 wd_method_dir 이 없을 때의 fallback) 가 이 이름을 쓴다. 지운 직후 `cp -p run_B18.sh run_B18.sh.new_layout` 로 같은 내용 (sha256 26f799ec9afe…) 을 되살렸고, 그 시험은 다시 통과. 이 파일을 없애려면 tests·_front_wan.sh 를 run_B18.sh 로 먼저 바꿔야 함.

- 삭제 2 (11-20, 사용자 "안 쓰는 repo 2 개만 지움"): `utils_local/third_party/Open-PhyGDPO/` (227,259,324 B, 608 파일, commit e51ad86203e2…, URL·commit 은 SOURCE_Open-PhyGDPO.md), `utils_local/third_party/PhyGenBench_mirror_6afd52f/` (7,537,293 B, 195 파일, commit 6afd52f9060b…, SOURCE_PhyGenBench.md). 우리 code·shell 참조 0 (research_log 의 조사 문서 2 개만 언급).

## 멈출 실행 기록 (11-20 17:1x KST, 사용자 카드 "멈추고 옮김")
- 저VRAM VJS 근사 (lowvram_vjs_matches_full_vjs, 노션 B26) 반복 루프: pid 3357491 = pgid 3357491 = sid, ppid 1 (다른 Claude 세션이 setsid 로 띄움), 경과 약 01:23, cwd `/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0`, env 중 특이값 `TMPDIR=/home/geonsoo/tmp`.
- 명령: `bash -c 'while :; do source shells/check/gpu_yield.sh && gpu_yield && bash shells/online/exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh; rc=$?; [[ $rc == 75 ]] || exit $rc; done'`
- 그룹 안: 루프 bash + `sleep 60` (gpu_yield 대기) 뿐, GPU 를 쓰는 python 없음 (Chrome 이 GPU 를 잡고 있어 양보 중).
- 건드리지 않을 다른 루프: pid 332974 (`ROUND1_HOURLY` date 루프, cwd ~), pid 536129 (MultiviewResearch FROZEN_STUDY 대기) — vd_jepa 아님.
- 이 세션에서 `kill -TERM -3357491` 은 권한 분류기가 막음 (11-20). 멈추기는 사용자 또는 띄운 세션이 해야 함.
- 다시 띄울 명령 (정리 뒤 새 경로, **나중에 사용자가 정할 때만**; 사용자 11-20: GPU 를 멈추게 하지 말 것, 지금은 띄우지 않음): ROOT 에서 `TMPDIR=$HOME/tmp setsid nohup bash -c 'while :; do source shells/others/check/gpu_yield.sh && gpu_yield && bash shells/online/exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh; rc=$?; [[ $rc == 75 ]] || exit $rc; done' >> workdir/_analysis/physical_aware/B26/record/log/loop.log 2>&1 < /dev/null &`
