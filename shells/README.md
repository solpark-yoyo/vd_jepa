# shells — 실행 입구·몸통·점검 (ROOT 에서 실행)

공통: `DRY_RUN=1` 명령만, `DETACH=1` 뒤에서 (setsid nohup), `FORCE=1` 조건부 선행 무시. exit: 2 조건 다름·입력 없음, 3 선행 없음, 4 구현 없음, 5 조건부 선행이 '예' 아님, 6 판단 불가, 75 GPU 양보, 124 시간 상한, 130 신호.
끊기면 같은 명령으로 이어서 돈다 (끝난 단위는 건너뜀, 학습은 resume.pt). batch 크기는 각 run 파일·`_cfg.sh` 의 `*_BATCH`.
실험 이름은 "<ID>: <이름>" (log 첫 줄·`<ID>.json` 의 "name"·LOOP_RESULTS 제목; `others/physical_aware/_todo.sh` 의 `_TODO_NAMES` 와 각 run 파일 둘째 줄).

## 트리 (2026-11-20 2 차; 사용자 확정: 맨 위 = online·offline·others·README.md)

```
shells/
  online/ · offline/        같은 꼴 (online = RTX 4090 공용 값, offline = H100 본 값; 값은 <mode>/physical_aware/_cfg.sh)
    exp_main/phy_aware/       physical aware 평가 = 논문 본 표, 영역 둘
      spectral/  baselines/{base,base_lora,pgml,pgml_trans}.sh   ours/{lpmc,…}.sh   make_table.sh  run_all.sh
      vjs/       baselines/{base,base_lora,videorepa,videorepa_released,physvid,wmreward,…}.sh   ours/{vjs_rw,aprx_vjs,vjs_infonce,…}.sh   make_table.sh  run_all.sh
    exp_main/_rows/{baselines,ours}/<method>_<model>.sh   method 행 (위 method shell 이 MODEL env 로 부름; workdir·ckpt 경로를 정함)
    exp_main/_all/             두 영역을 한 번에: all_methods_<model> · extra_benches_<model> · make_full_table_<model> · main_table_wan21 …
    exp_add/vjs_phy/ · exp_add/eval_repro/   생성 없는 보조 실험
    physical_aware/_cfg.sh
  others/                    online·offline 밖 shell 전부
    _common.sh · _paths.sh · _runtime_env.sh · _exp.sh   공통 (ROOT·PY·경로 조립·실험 key)
    check/                   점검 (smoke·pytest·check_layout·codex_review·preflight·gpu_wait/yield …)
    physical_aware/          몸통 (<의미 이름>_body.sh, _front_wan·_front_cogvideox·_todo·_paths·_exp_keys.tsv …)
    exp_main/                옛 판 (JEPA-OpenVid M0~M3, ImageNet64, physical_aware *_v1.sh)
```

- method shell: `MODEL=wan22` (기본) · `wan21` · `cogvideox`. base = 원본 (학습 없음), base_lora = L_FM 만 LoRA, lpmc = LPMC translation.
- 실험 key: 진입 shell 은 TODO 번호를 배정하지 않는다. `others/_exp.sh` 가 파일 이름 (EXP_NAME) 으로 `others/physical_aware/_exp_keys.tsv` 에서 결과 key 를 찾는다 (옛 결과 폴더 그대로 = resume). 새 실험은 결과 key 칸에 EXP_NAME.

## 실험 shell ↔ 노션 번호 (번호는 이 표에만)

| 실험 (shell 이름) | 자리 (`shells/<mode>/` 아래) | 노션 번호 | 짧은 이름 |
|---|---|---|---|
| full_vjs_measurable_intphys | `exp_add/vjs_phy/full_vjs_measurable_intphys.sh` | B1 | 그룹별 VJS 측정 |
| full_vjs_measurable_intphys_v1 | `others/…` | B1 | 그룹별 VJS 측정 |
| tuned_aprx_vjs_matches_full_vjs | `exp_add/vjs_phy/tuned_aprx_vjs_matches_full_vjs.sh` | B10 | 근사 VJS 개선 |
| vjs_pair_verdict_is_valid | `exp_main/phy_aware/vjs/ours/vjs_pair_verdict_is_valid.sh` | B11 | VJS 짝 판정 타당성 |
| vjs_dpo_lora_improves_phys | `exp_main/phy_aware/vjs/ours/vjs_dpo_lora_improves_phys.sh` | B12 |  |
| wmreward_bon_improves_phys | `exp_main/phy_aware/vjs/baselines/wmreward_bon_improves_phys.sh` | B13 |  |
| motion_loss_lora_improves_phys | `exp_main/phy_aware/vjs/ours/motion_loss_lora_improves_phys.sh` | B14 |  |
| videorepa_official_reproduces | `exp_main/phy_aware/vjs/baselines/videorepa_official_reproduces.sh` | B15 |  |
| cogvideox_480p_memtest | `others/…` | B16 |  |
| cogvideox_backend_smoke | `others/…` | B16 |  |
| cogvideox_vjs_loss_beats_videorepa | `exp_main/phy_aware/vjs/ours/cogvideox_vjs_loss_beats_videorepa.sh` | B16 |  |
| lora_keeps_fm_loss_on_probe | `exp_main/phy_aware/vjs/baselines/lora_keeps_fm_loss_on_probe.sh` | B17 |  |
| vjs_infonce_lora_improves_phys | `exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh` · `exp_main/phy_aware/vjs/ours/vjs_infonce_lora_improves_phys.sh.new_layout` | B18 |  |
| lora_ranks_hold_on_ref_benches | `exp_main/phy_aware/vjs/baselines/lora_ranks_hold_on_ref_benches.sh` | B19 |  |
| full_vjs_separates_phys | `exp_add/vjs_phy/full_vjs_separates_phys.sh` | B2 | 그룹별 점수 구분 확인 |
| full_vjs_separates_phys_v1 | `others/…` | B2 | 그룹별 점수 구분 확인 |
| vjs_ranks_gen_videos | `exp_main/phy_aware/vjs/ours/vjs_ranks_gen_videos.sh` | B20 |  |
| vjs_rank_agrees_pc_wmreward | `exp_main/phy_aware/vjs/ours/vjs_rank_agrees_pc_wmreward.sh` | B21 |  |
| vjs_bon_matches_wmreward_bon | `exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon.sh` | B24 |  |
| lowvram_vjs_matches_full_vjs | `exp_add/vjs_phy/lowvram_vjs_matches_full_vjs.sh` | B26 |  |
| vjs_triplets_agree_pc | `exp_main/phy_aware/vjs/ours/vjs_triplets_agree_pc.sh` | B28 |  |
| vjs_reward_lora_improves_phys | `exp_main/phy_aware/vjs/ours/vjs_reward_lora_improves_phys.sh` | B3 | VJS 가중 reward LoRA |
| vjs_reward_lora_improves_phys_v1 | `others/…` | B3 | VJS 가중 reward LoRA |
| vjs_draft_lora_improves_phys | `exp_main/phy_aware/vjs/ours/vjs_draft_lora_improves_phys.sh` | B3b | VJS 미분 LoRA (DRaFT) |
| vjs_aux_loss_lora_improves_phys | `exp_main/phy_aware/vjs/ours/vjs_aux_loss_lora_improves_phys.sh` | B3c | VJS 보조 loss LoRA (base + λ·VJS) |
| contrastive_vjs_beats_single_vjs | `exp_main/phy_aware/vjs/ours/contrastive_vjs_beats_single_vjs.sh` | B4 | contrastive VJS reward LoRA |
| contrastive_vjs_beats_single_vjs_v1 | `others/…` | B4 | contrastive VJS reward LoRA |
| vjs_lora_improves_pgml_metrics | `exp_main/phy_aware/vjs/ours/vjs_lora_improves_pgml_metrics.sh` | B5 | VJS LoRA 영상 PGML 평가 |
| aprx_vjs_separates_phys | `exp_add/vjs_phy/aprx_vjs_separates_phys.sh` | B6 | 근사 VJS 구분 확인 |
| aprx_vjs_separates_phys_main_all | `exp_add/vjs_phy/aprx_vjs_separates_phys_main_all.sh` | B6 | 근사 VJS Main 전체 |
| jsgd_aprx_vjs_separates_phys | `exp_add/vjs_phy/jsgd_aprx_vjs_separates_phys.sh` | B6 | 근사 VJS 구분 확인 |
| aprx_vjs_matches_full_vjs | `exp_add/vjs_phy/aprx_vjs_matches_full_vjs.sh` | B7 | 근사 VJS 타당성 (그룹별 20) |
| vjs_loss_beats_videorepa | `exp_main/phy_aware/vjs/ours/vjs_loss_beats_videorepa.sh` | B9 | LoRA loss 비교 |

## 점검 (`shells/others/check/`)

| shell | 하는 것 |
|---|---|
| `smoke.sh` | TODO·milestone·단계 shell DRY_RUN + `pytest.sh` |
| `pytest.sh` | `utils_local/check/tests` (CPU, 작은 무작위 model) |
| `check_layout.sh` | ckpt·workdir·shells 경로 규칙 점검 (새 code·shell 은 GPU 실행 전에 통과) |
| `check_bench_protocol.sh` | 평가 protocol (prompt·seed·집계) 점검 |
| `env_check.sh` | `env/requirements_code.txt` 대 지금 python |
| `ckpt_check.sh` | `ckpt/` 대 `utils_local/check/ckpt_manifest.json` |
| `image_smoke.sh` | image 안에서 pytest |
| `preflight_official.sh` | 정석 설정 (`run_all_official.sh`) 입력이 다 있는지 (읽기만) |
| `rename_shells_261120.sh` | 옛 번호 이름 shell → 새 자리 (대응표 `research_log/shell_rename_map_261120.tsv`; 기본 계획만, `--apply` 실제, 돌고 있는 실행이 있으면 거부) |
| `cogvideox_backend_smoke.sh` | CogVideoX-5B backend 가 4090 에서 학습·이어 하기·생성까지 도는지 (2 clip, 3 step) |
| `cogvideox_480p_memtest.sh` | CogVideoX-5B 480×720×49 GPU peak 메모리 (offline H100) |
| `codex_review.sh` | `codex exec -s read-only` 코드 리뷰 → `research_log/<TOPIC>/review/` |
| `gpu_wait.sh` · `gpu_yield.sh` | GPU 가 빌 때까지 / 다른 process 가 오면 양보 |
| `monitor.sh` | jepa_score run 상태 표 (읽기만) |
| `run_check.sh` | JEPA-OpenVid 기능 확인 (M0 가 부름) |
| `convert_wan21_diffusers.sh` · `setup_physvid_env.sh` | Wan2.1 diffusers 변환 / PhysVid env 준비 |
| `migrate_workdir_261118.sh` · `migrate_workdir_261119.sh` · `move_phygenbench_ckpt_261118.sh` | 옛 결과·ckpt 옮기기 (기본 목록만) |

## JEPA-OpenVid · ImageNet64 (`others/exp_main/`, 입구는 `shells/others/exp_main/…` 전달 stub)

- `jepa_openvid/run_M0.sh` … `run_M3.sh` (milestone: M0 GPU sanity, M1 표본 측정, M2 변형 paired 분석, M3 재현성), 단계 `00_sample`·`00b_fetch`·`01_measure`·`02_topk`·`04_analyze`, 값 `_cfg.sh`. 결과 `workdir/jepa_score/videos=<DATA>/…`, 판정 `workdir/exp_main/jepa_openvid/milestones/`.
- `imagenet64/01_measure.sh`, `02_topk.sh` → `workdir/jepa_score/imagenet64=<split>/…`.
