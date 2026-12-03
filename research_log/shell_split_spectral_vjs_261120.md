# exp_main 을 spectral / vjs 로 나누는 안 (2026-11-20, 표만 — 아직 옮기지 않음)

결론: `shells/<online|offline>/exp_main/` 을 loss 계열 두 폴더 `spectral/` (주파수·위상·motion loss: PGML·PGML-trans·LPMC-trans) 와 `vjs/` (V-JEPA score 계열) 로 나누고, 각 폴더에 **baseline 마다 shell 하나** (`vs_<baseline>_<model>.sh` = 그 계열 ours 전부 + 그 baseline 한 행을 같은 조건으로 학습→생성→평가 + 그 둘만의 비교 표) 를 둔다. 지금의 method 행 shell 40 쌍은 지우지 않고 공용 helper 자리 `exp_main/_rows/` 로 옮겨 vs_* 가 부른다 (같은 행을 두 계열이 같이 쓰므로; workdir·ckpt 경로는 행 shell 이 정하므로 그대로 = resume 유지). 애매한 것 4 개는 "확인 필요".

## 1. 새 트리
```
shells/<mode>/exp_main/
  spectral/
    vs_wan_original_<model>.sh      ours(lpmc_trans) + baseline(LoRA 없음)          → 표 make_table 의 그 두 행
    vs_base_lora_<model>.sh         ours + base (flow matching 만 LoRA)
    vs_videorepa_<model>.sh         ours + VideoREPA 재학습 (cogvideox 는 + 공개 LoRA released·official)
    vs_pgml_<model>.sh              ours + PGML full
    vs_pgml_trans_<model>.sh        ours + PGML translation
    vs_physvid_wan21.sh             ours + PhysVid 공개 (wan21 만)
    ours_rows_<model>.sh            spectral ours 행만
    make_table_<model>.sh           spectral ours + baseline 전부의 표
    motion_loss_lora_improves_phys.sh   (B14, 지금 vjs_lora 아래)
  vjs/
    vs_wan_original_<model>.sh · vs_base_lora_<model>.sh · vs_videorepa_<model>.sh · vs_physvid_wan21.sh · vs_wmreward_bon_wan22.sh
    ours_rows_<model>.sh            vjs ours 행 (aprx_vjs, vjs_rw, vjs_rw_temporal, vjs_infonce, vjs_infonce_temporal, vjs_draft, vjs_guidance)
    make_table_<model>.sh
    <주장>.sh                       VJS TODO 실험 (아래 3 절; 지금 vjs_lora·vjs_gen_rank·bon_reward 아래)
  _rows/{baselines,ours}/<method>_<model>.sh     method 한 행 (지금 lora_phys_gain/{baselines,ours}/ 그대로 옮김, vs_* 가 부름)
  _all/                              두 계열을 같이 도는 묶음 (확인 필요 2)
```
- `<model>` = 파일 이름 끝 `_wan22` · `_wan21` · `_cogvideox` (지금 `_wan` 은 `_wan22` 로). 근거: 바탕 모델마다 앞단이 다름 (`_front_wan.sh` + `_wan21_env.sh` / `_front_cogvideox.sh`) 이고 행 shell 이 model 별 파일로 이미 나뉘어 있어서, env 변수 하나로 합치면 행 shell 을 다시 짜야 함. 이름 끝 model 이면 행 shell 은 그대로 두고 vs_* 만 얇게 만들 수 있음.
- vs_* 는 얇은 shell: `ONLY="<baseline> <계열 ours…>"` 로 `_rows` 를 차례로 부르고 (끝난 단위는 행 shell 의 resume 으로 건너뜀), 끝에 `ROWS=…` 로 make_table. 같은 행이 여러 vs_* 에 나와도 두 번째부터는 resume 으로 건너뜀.

## 2. method 행 → 계열
| 행 (`lora_phys_gain/…`) | 계열 | 새 자리 |
|---|---|---|
| baselines/baseline_* | 두 계열 공용 (Wan·CogVideoX 원본) | `_rows/baselines/` + 각 계열 `vs_wan_original_*` |
| baselines/base_* | 공용 (FM-only LoRA) | `_rows/baselines/` + `vs_base_lora_*` |
| baselines/videorepa_* · videorepa_released_cogvideox · videorepa_official_cogvideox | 공용 | `_rows/baselines/` + `vs_videorepa_*` |
| baselines/physvid_wan21 | 공용 | `_rows/baselines/` + `vs_physvid_wan21` |
| baselines/pgml_* · pgml_trans_* | spectral 의 baseline | `_rows/baselines/` + `spectral/vs_pgml*_*` |
| baselines/wmreward_wan | vjs 의 baseline (BoN reward) | `_rows/baselines/` + `vjs/vs_wmreward_bon_wan22` |
| ours/lpmc_trans_* | spectral ours | `_rows/ours/` + `spectral/ours_rows_*` |
| ours/aprx_vjs_* · vjs_rw* · vjs_infonce* · vjs_draft_wan · vjs_guidance_wan | vjs ours | `_rows/ours/` + `vjs/ours_rows_*` |

## 3. 지금 묶음 → 새 자리 (online·offline 같음)
| 지금 | 새 자리 | 이유 |
|---|---|---|
| `lora_phys_gain/table_<m>.sh` | `spectral/make_table_<m>.sh`·`vjs/make_table_<m>.sh` (`ROWS` 로 계열 행만) | 표를 계열별로 |
| `lora_phys_gain/all_rows_<m>.sh`, `bench_rows_<m>.sh`, `main_rows_wan21.sh`, `rest_rows_wan21.sh`, offline `all_rows_official.sh` | `_all/` (이름 `all_methods_<m>.sh`, `extra_benches_<m>.sh`, `main_table_wan21.sh`, `main_table_rest_wan21.sh`, `official_all_models.sh`) | **확인 필요 2**: 두 계열을 한 번에 도는 묶음·VideoPhy-2·PhyGenBench 추가 bench 를 남길지, 계열별 `ours_rows`·`make_table` 로 충분한지 |
| `vjs_lora/vjs_reward_lora_improves_phys` (B3), `vjs_draft_lora_improves_phys` (B3b), `vjs_aux_loss_lora_improves_phys` (B3c), `contrastive_vjs_beats_single_vjs` (B4), `vjs_lora_improves_pgml_metrics` (B5), `vjs_loss_beats_videorepa` (B9), `vjs_dpo_lora_improves_phys` (B12), `vjs_infonce_lora_improves_phys` (B18, + .new_layout), `cogvideox_vjs_loss_beats_videorepa` (B16) | `vjs/` | VJS loss·reward LoRA |
| `vjs_lora/motion_loss_lora_improves_phys` (B14) | `spectral/` | PGML·LPMC motion loss |
| `vjs_lora/lora_keeps_fm_loss_on_probe` (B17) | **확인 필요 1** (`vjs/` 또는 `spectral/`) | probe 가 VJS·motion 두 계열 arm 을 같이 봄 |
| `vjs_lora/lora_ranks_hold_on_ref_benches` (B19) | **확인 필요 1** | 두 계열 LoRA 를 같이 재평가 |
| `vjs_lora/{lora_arms_on_videophy_vp10, reward_loras_videophy_scores, reward_loras_pgml_scores, loss_arms_eval_before_vjs}` (adhoc B2c·B3·B9) | `vjs/` | VJS arm 평가 |
| `vjs_gen_rank/*` (B11·B20·B21·B28) | `vjs/` | VJS 순위·짝 |
| `bon_reward/{wmreward_bon_improves_phys (B13), vjs_bon_matches_wmreward_bon (B24)}` | `vjs/` | BoN 의 reward 를 VJS 로 (B13 은 그 baseline) |
| `cogvideox_repro/*` (B15·B15vp2) | **확인 필요 3**: `_rows/baselines/` 쪽 (VideoREPA 재현은 baseline 확인) 또는 `vjs/vs_videorepa_cogvideox` 의 앞 단계 | 계열이 아니라 baseline 재현 |
| exp_add/* (vjs_phy·eval_repro) | 그대로 | exp_add 는 이번 범위 밖 |

## 4. 확인 필요
1. B17·B19 (두 계열을 같이 보는 실험): `vjs/` 에 둘지, `exp_main/` 바로 아래 공용 묶음에 둘지.
2. 두 계열을 한 번에 도는 묶음 (`all_rows`·`bench_rows`·`main_rows`·`official`) 을 `_all/` 에 남길지.
3. B15·B15vp2 (CogVideoX VideoREPA 공식 재현) 의 자리.
4. 지금 `_wan` (=Wan2.2-5B) 을 파일 이름에서 `_wan22` 로 바꿀지 (code 안 model key `wan` 은 그대로).

## 5. 그다음 순서 (사용자가 표를 확인한 뒤)
대응표 tsv → 이름 바꾸기 도구 (지난번 `rename_shells_261120` 과 같은 방식, vs_*·ours_rows·make_table 새 shell 은 얇게 새로 씀) → Codex 2 round → bash -n·DRY_RUN 전후 비교 (workdir·ckpt 경로 같음) → 도는 실행이 쓰는 파일 빼고 mv → shells/README·CLAUDE.md.

## 6. 기본안 확정 (coordinator 11-20 06:31): B17·B19 → `vjs/`, 두 계열 묶음 → `_all/`, B15·B15vp2 → `baseline_repro/`, 파일 이름 `_wan` → `_wan22` (code model 키 그대로). 대응표 `research_log/shell_split_map_261120.tsv` (140 줄), 얇은 shell 78 개는 `utils_local/check/split_vs_shells_261120.py` 가 만듦.

## 7. shells/ 맨 위는 online/·offline/·others/ (+ README.md) 만 (사용자 11-20 "shells 안에 offline, online, others 폴더만")
| 지금 맨 위 | 새 자리 | 참조 (파일 수, 11-20 grep) | 비고 |
|---|---|---|---|
| `shells/check/*.sh` (13, 전달 stub) | 지움 → 본체 `shells/others/check/` | 29 | 한 줄 stub, 본체 있음 확인 |
| `shells/common/physical_aware/*.sh` (21, 전달 stub) | 지움 → 본체 `shells/others/physical_aware/` | 38 (+ `wd_shell common/…` 은 others 를 먼저 찾으므로 그대로 동작) | 〃 |
| `shells/exp_main/**` (23, 전달 stub; jepa_openvid·imagenet64·옛 physical_aware) | 지움 → 본체 `shells/others/exp_main/` | 25 | 〃 |
| `shells/_common.sh` | `shells/others/_common.sh` (지금 그 자리의 3 줄 전달 stub 을 본체로 바꿈) | 16 + 상대 경로 `…/../_common.sh` 꼴 다수 | ROOT 찾기는 자기 자리에서 위로 올라가므로 그대로 |
| `shells/_paths.sh` | `shells/others/_paths.sh` | 52 + 상대 경로 `…/../../../_paths.sh` 꼴 약 110 | ROOT 없을 때 기본값을 `../..` 로 |
| `shells/_runtime_env.sh` | `shells/others/_runtime_env.sh` | 2 + 상대 경로 7 | |
| `shells/README.md` | 그대로 (문서) | – | |
- 도구 `utils_local/check/flatten_shells_top_261120.py` (기본 계획만, `--apply`, 돌고 있는 실행이 있으면 거부): stub 57 개 지움, 낱 shell 3 개 옮김, 참조 236 파일 고침 (글자 `shells/check/…`·`shells/_paths.sh` 와 자기 자리 기준 상대 경로). 실험 python 의 주석 속 옛 경로는 code 지문 때문에 남김.
- check_layout: "shells/ 맨 위는 online·offline·others·README.md 만" 검사 추가.
