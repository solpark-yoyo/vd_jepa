# QUICKSTART (H100) — 주제 B: JEPA Score ↔ physical plausibility (meeting 261105), 새 폴더 판 (2026-11-16)

agent 없이 명령만 따라 하면 B1 → B2 결과가 나온다. B3·B4 는 구현 없음 (exit 4). 옛 판 (aris 하네스 idea 폴더 기준): `harness/QUICKSTART_H100.md`.
계획: `EXPERIMENT_PLAN.md`, 설명: `OFFLINE_HANDOFF.md` (경로는 옛 idea 폴더 기준), TODO: `TODO_LIST_B.md`.

## 0. 필요한 것

| 항목 | 크기 | 오프라인 서버의 자리 (ROOT = 이 폴더) |
|---|---|---|
| 이 폴더 (code·shells·env·examples·research_log, ckpt 제외) | 수 MB + `env/ddiff` 132 MB | 그대로 |
| base image `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214` | – | 이미 있어야 함 (image ID 같게) |
| V-JEPA 2 `vjepa2-vitl-fpc64-256` | 1.3 GB (`model.safetensors` 외 2 파일; `original/` 5.1 GB 는 불필요) | `ckpt/original_ckpt/vjepa2-vitl-fpc64-256/` (손으로; 목록 `research_log/ckpt_structure_261116.md`) |
| IntPhys 2 (`Main`, `Debug`) | 1.82 GB 전체 | `datasets/IntPhys2/` (HF `facebook/IntPhys2`, CC BY-NC: 평가만) 또는 `PS_DATA_ROOT=<상위>` |

예상 시간: Debug 시험 8 clip 수 분 → clip 당 초 s16 → B1 Main 1,012 clip (B1_MAX_HOURS=18 누적 상한, 넘으면 "중단" 후 같은 명령으로 이어짐). 1,012 × s16 > 18 h 이면 측정 **전에** `N_SCENES=N SCENE_SEED=0` (N = ⌊18 × 3600 / (4 × s16)⌋). B2 는 CPU 수 초.

## 1. image·container

```bash
bash env/load.sh                                  # sha256 → ddiff load → tag vd-jepa:h100
docker run --rm -it --gpus '"device=0"' --shm-size 16g -v $PWD:/workspace/root -w /workspace/root vd-jepa:h100 bash
export B_PYTHON=/ddiff-base/py3.10-torch2.9.0/.venv/bin/python CUDA_VISIBLE_DEVICES=0
bash shells/others/check/ckpt_check.sh                   # TODO=B1 로 그 TODO 만. 빠진 파일이 있으면 여기서 멈춤
bash shells/others/check/smoke.sh                        # DRY_RUN + 단위 시험. "[Done] smoke exit 0" 이면 다음
```

## 2. B1 (M0)

```bash
SPLIT=Debug LIMIT_SCENES=2 bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh   # 시험 8 clip → workdir/exp_main/physical_aware/B1/B1_scores/Debug_T=16_fps=4/timing.csv
$B_PYTHON -m utils_local.jepa_score.topk_video --scores_dir workdir/exp_main/physical_aware/B1/B1_scores/Debug_T=16_fps=4 \
   --data_root datasets/IntPhys2/Debug --model_key ckpt/original_ckpt/vjepa2-vitl-fpc64-256 --out workdir/exp_main/physical_aware/B1/pilot_sheet --ns 4 --sheet_frames 16
bash shells/others/exp_main/physical_aware/full_vjs_measurable_intphys_v1.sh     # 본 측정 (Main). 길면 DETACH=1 …; 끊기면 같은 명령
```
판정: `workdir/exp_main/physical_aware/B1/B1.json` 의 `verdict`. 위반 시점이 window 안인지: `B1/B1_coverage_Main_T=16_fps=4_summary.json`.

## 3. B2 (M1, CPU)

```bash
bash shells/others/exp_main/physical_aware/full_vjs_separates_phys_v1.sh     # 같은 SPLIT 의 B1 측정이 끝나야 (아니면 exit 3); complete quartet 0 이면 exit 6
```
판정: `B2/B2.json` (예 = 부호 검정 p<0.05, |AUROC−0.5|≥0.1, 두 방향 일치), 자세히 `B2/B2_detail.json`, `B2/B2_floor/floor.json`.

## 4. 결과 보는 곳

- `research_log/physical_aware/LOOP_RESULTS.md` (TODO 가 끝날 때마다 블록), `workdir/exp_main/physical_aware/<TODO>/` (json·log).
- 바깥으로 가져갈 것: `workdir/exp_main/physical_aware/`, `research_log/physical_aware/LOOP_RESULTS.md`.
