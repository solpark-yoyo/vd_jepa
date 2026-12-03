# 폐쇄망 smoke 명령 (2026-11-20 shell 정리 뒤, 새 경로 기준) — 사용자가 직접 돌림

결론: 정리 뒤 확인은 ① CPU 점검 (DRY_RUN·pytest·경로 규칙) → ② 영역마다 `SMOKE=1` 로 method 한 줄씩 → ③ 영역 표. GPU 를 쓰는 것은 ② 부터. 모든 명령은 ROOT (`ori_vd_jepa_0`) 에서, 끊기면 같은 명령으로 이어서 돈다.

## 0. 공통
- 바탕 모델: `MODEL=wan22` (기본, Wan2.2-TI2V-5B) · `wan21` (Wan2.1-T2V-1.3B) · `cogvideox` (CogVideoX-5B). method 마다 있는 모델만 됨 (없으면 exit 2 + 있는 목록 출력).
- `SMOKE=1` = 아주 짧게 (method 당 최대 `SMOKE_MAX_MIN` 분, prompt 1 개; 결과는 `workdir/offline/exp_smoke/…`). `DRY_RUN=1` = 명령만 출력, 아무것도 안 씀.
- image: `bash env/load.sh` → `docker run --rm -it --gpus all --shm-size 64g -v $PWD:/workspace/root -w /workspace/root vd-jepa:h100 bash`.

## 1. CPU 점검 (GPU 안 씀)
```bash
bash shells/others/check/ckpt_check.sh            # ckpt 목록
bash shells/others/check/preflight_official.sh    # 정석 설정 입력 (읽기만)
bash shells/others/check/smoke.sh                 # 진입 shell DRY_RUN + pytest (CPU)
bash shells/others/check/check_layout.sh          # 경로·shell 자리 규칙 (shells/ 맨 위 = online·offline·others·README.md)
for f in shells/offline/exp_main/phy_aware/*/{baselines,ours}/*.sh; do DRY_RUN=1 bash "$f" > /dev/null 2>&1; echo "$? $f"; done
```
기대: 모두 exit 0 (method 가 없는 MODEL 은 exit 2). pytest 의 `test_offline_entry` 1 개 실패는 정리 전부터 있던 것.

## 2. 영역별 method smoke (GPU) — `shells/offline/exp_main/phy_aware/<영역>/<쪽>/<method>.sh`
| 영역/쪽 | method shell | 있는 MODEL | smoke 명령 (예) | 결과 자리 (SMOKE) |
|---|---|---|---|---|
| spectral/baselines | `base.sh` (원본, 학습 없음) | wan22·wan21·cogvideox | `SMOKE=1 MODEL=wan22 bash shells/offline/exp_main/phy_aware/spectral/baselines/base.sh` | `workdir/offline/exp_smoke/<ckpt>/baseline/…` |
| | `base_lora.sh` (L_FM 만 LoRA) | 〃 | `SMOKE=1 MODEL=wan22 bash …/spectral/baselines/base_lora.sh` | `…/base/<k=v>/…/seed=0/` + LoRA `ckpt/lora_ckpt/ours/<바탕>/base/B9/…` |
| | `pgml.sh` · `pgml_trans.sh` | 〃 | `SMOKE=1 bash …/spectral/baselines/pgml.sh` | `…/pgml/…` · `…/pgml_trans/…` |
| spectral/ours | `lpmc.sh` (LPMC translation) | 〃 | `SMOKE=1 bash …/spectral/ours/lpmc.sh` | `…/lpmc_trans/…` |
| vjs/baselines | `base.sh` · `base_lora.sh` | 〃 | spectral 과 같은 행 (같은 결과 폴더, 두 번째는 resume 으로 건너뜀) | 〃 |
| | `videorepa.sh` · `videorepa_released.sh` | 3 개 · cogvideox | `SMOKE=1 bash …/vjs/baselines/videorepa.sh` | `…/videorepa/…` |
| | `physvid.sh` | wan21 (기본) | `SMOKE=1 bash …/vjs/baselines/physvid.sh` | `…/physvid/…` |
| | `wmreward.sh` | wan22 (base 생성 뒤) | `SMOKE=1 bash …/vjs/baselines/base.sh && SMOKE=1 bash …/vjs/baselines/wmreward.sh` | `…/wmreward_bon/…` |
| vjs/ours | `aprx_vjs.sh` · `vjs_rw.sh` · `vjs_rw_temporal.sh` · `vjs_infonce.sh` · `vjs_infonce_temporal.sh` | 3 개 | `SMOKE=1 MODEL=wan21 bash …/vjs/ours/vjs_rw.sh` | `…/<method>/…` |
| | `vjs_draft.sh` · `vjs_guidance.sh` | wan22 | `SMOKE=1 bash …/vjs/ours/vjs_draft.sh` | `…/vjs_draft/…` · `…/vjs_guidance/…` |

영역 전체 한 번에: `SMOKE=1 MODEL=wan22 bash shells/offline/exp_main/phy_aware/vjs/run_all.sh` (행 다 돌린 뒤 영역 표).

## 3. 영역 표 (CPU)
```bash
SMOKE=1 MODEL=wan22 bash shells/offline/exp_main/phy_aware/spectral/make_table.sh
SMOKE=1 MODEL=wan22 bash shells/offline/exp_main/phy_aware/vjs/make_table.sh
```
결과: `workdir/offline/exp_smoke/<ckpt>/_tables/physical_aware/videophy/<setting>/main/{spectral,vjs}/main_table.{csv,md,json}` (전체 표 `main/` 은 덮지 않음).

## 4. 본 표 밖 실험 (vjs/ours·baselines, 사용자 11-20 분류)
- 우리 아이디어 (`vjs/ours/`): `vjs_reward_lora_improves_phys.sh`, `vjs_draft_lora_improves_phys.sh`, `vjs_aux_loss_lora_improves_phys.sh`, `contrastive_vjs_beats_single_vjs.sh`, `vjs_lora_improves_pgml_metrics.sh`, `vjs_loss_beats_videorepa.sh`, `vjs_dpo_lora_improves_phys.sh`, `vjs_infonce_lora_improves_phys.sh` (online), `cogvideox_vjs_loss_beats_videorepa.sh`, `vjs_pair_verdict_is_valid.sh`, `_gen_rank_stage.sh`, `_rank_corr_stage.sh`, `vjs_triplets_agree_pc.sh`, `vjs_bon_matches_wmreward_bon.sh`. `spectral/ours/motion_loss_lora_improves_phys.sh` (PGML·LPMC motion loss).
- 단순 실행·재현 (`vjs/baselines/`): `wmreward_bon_improves_phys.sh`, `videorepa_official_reproduces.sh`, (online) `lora_keeps_fm_loss_on_probe.sh`, `lora_ranks_hold_on_ref_benches.sh`, `videorepa_official_reproduces_videophy2.sh`, 평가 묶음 4 개.
- smoke: 각 shell 에 `DRY_RUN=1` 먼저, 그다음 shell 머리말의 작은 설정 (online 값) 으로. 결과 자리는 옛 key 그대로 (`workdir/_analysis/physical_aware/<결과 key>/`, `…/_runs/physical_aware/<결과 key>/`; 결과 key 표 = `shells/others/physical_aware/_exp_keys.tsv`).
