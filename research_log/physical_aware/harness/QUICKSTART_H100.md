# QUICKSTART (H100) — 주제 B: JEPA Score ↔ physical plausibility (meeting 261105)

agent 없이 명령만 따라 하면 TODO B1 → B2 의 결과가 나온다. B3·B4 는 아직 구현 없음 (아래 6).
자세한 설명: `ideas/idea_01/OFFLINE_HANDOFF.md`, 계획: `ideas/idea_01/refine-logs/EXPERIMENT_PLAN.md`.

## 0. 필요한 것과 시간
| 항목 | 크기 | 출처 |
|---|---|---|
| 묶음 `aris_ps_v0_run_261105_jepa.tar.gz` (+ `.sha256`) | 약 2.5 MB | HF `ParkSol/aris-ps` (private) `bundles/` |
| image 차분 `aris-ps-run_20261114_jepa-h100.ddiff.tar.gz` (+ `.sha256`) | 131,833,250 bytes | HF `ParkSol/aris-ps` `ddiff/` |
| base image `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214` | – | 오프라인 서버에 이미 있어야 함 (image ID 같아야 함) |
| IntPhys 2 (`Main`, `Debug`) | 1.82 GB 전체 | HF `facebook/IntPhys2` (CC BY-NC 4.0, 평가 목적만 — 우리 HF 에 올리지 않음) |
| V-JEPA 2 가중치 `vjepa2-vitl-fpc64-256` | 1.3 GB | 내 HF `ParkSol/ori_vd_jepa` 의 `ckpt/original_ckpt/` (서버에 있음) |

예상 시간 (H100 1 장): 2 의 시험 (8 clip) 수 분 → clip 당 초 s16 확인 → B1 Main 1,012 clip = 1,012 × s16 초
(s16 미측정. T = 16 exact Jacobian 은 clip 당 1,024 번 backward). **규칙** (계획서 예산 표): B1 은 18 GPU-h 까지
(`B1_MAX_HOURS=18`, 측정 폴더별 누적, 넘으면 "중단" 으로 멈추고 같은 명령으로 이어짐). 1,012 × s16 > 18 h 이면 측정 **전에**
`N_SCENES=N SCENE_SEED=0` (N = ⌊18 × 3600 / (4 × s16)⌋, condition 층화 scene 표본) 으로 정한다. B2 는 CPU 수 초.

## 1. 받기·확인·풀기 (반입 경로에서)
```bash
hf download ParkSol/aris-ps --repo-type dataset --local-dir ./aris-ps \
   --include "bundles/aris_ps_v0_run_261105_jepa.tar.gz*" "ddiff/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz*"
cd aris-ps
sha256sum bundles/aris_ps_v0_run_261105_jepa.tar.gz   # .sha256 파일의 첫 칸과 같아야 함 (그 파일 안 경로는 4090 절대경로)
(cd ddiff && sha256sum -c aris-ps-run_20261114_jepa-h100.ddiff.tar.gz.sha256)   # 4dfa106c…7f3b
tar xzf bundles/aris_ps_v0_run_261105_jepa.tar.gz -C <작업 폴더>                 # → <작업 폴더>/aris_ps_v0/
hf download facebook/IntPhys2 --repo-type dataset --local-dir <data>/IntPhys2    # → <data>/IntPhys2/{Main,Debug}/{metadata.csv,Videos/}
```

## 2. image 복원 (base 가 있는 서버에서, 한 번만)
```bash
ddiff load ddiff/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz     # → aris-ps-run_20261114_jepa:h100
#   JEPA-OpenVid (run_20261114_jepa) 를 이미 load 했으면 같은 image 이므로 건너뜀
```

## 3. container
```bash
docker run --rm -it --gpus '"device=0"' --shm-size 16g \
  -v <작업 폴더>/aris_ps_v0:/w/aris_ps_v0 -v <data>:/data -v <가중치 상위>:/ckpt \
  -w /w/aris_ps_v0/runs/run_261105_jepa/ideas/idea_01 aris-ps-run_20261114_jepa:h100 bash
# container 안
export B_PYTHON=/ddiff-base/py3.10-torch2.9.0/.venv/bin/python PS_DATA_ROOT=/data \
       MODEL_KEY=/ckpt/vjepa2-vitl-fpc64-256 CUDA_VISIBLE_DEVICES=0
#   MODEL_KEY 폴더에 model.safetensors 가 있어야 함. 대신 PS_HF_CKPT_DIR=<…> (안에 ParkSol/ori_vd_jepa/) 도 됨
bash RUN.sh smoke            # 1 분: shell 4 개 DRY_RUN + 단위 시험. "[smoke] exit 0" 이면 다음
```

## 4. B1 (M0): 타당·위반 video 의 JEPA-SCORE
```bash
SPLIT=Debug LIMIT_SCENES=2 bash shells/run_B1.sh       # 시험 8 clip: results/B1_scores/Debug_T=16_fps=4/timing.csv 의 total_s·peak_vram_mib 확인
$B_PYTHON -m utils_local.jepa_score.topk_video --scores_dir results/B1_scores/Debug_T=16_fps=4 \
   --data_root /data/IntPhys2/Debug --model_key $MODEL_KEY --out results/B1_pilot_sheet --ns 4 --sheet_frames 16
#   → results/B1_pilot_sheet/*_sheet.png: model 이 실제로 본 16 frame (crop 뒤). 위반 장면이 보이는지 몇 개 눈으로 확인
bash shells/run_B1.sh                                  # 본 측정 (Main). 길면: DETACH=1 bash shells/run_B1.sh → tail -f logs/B1.log
#   예산이 모자라면 처음부터: N_SCENES=<N> SCENE_SEED=0 bash shells/run_B1.sh (층화 부분 표본, 결과는 "Main subset")
#   끊기면 같은 명령을 다시 (잰 video 는 건너뜀, 누적 시간은 results/B1_scores/…/b1_budget.json). 멈출 때는 Ctrl-C
```
판정: `results/B1.json` 의 `verdict` = 예 (타당·위반 모두 score 가 나옴). 위반 시점이 측정 window 안인지는
`results/B1_coverage_Main_T=16_fps=4_summary.json`.

## 5. B2 (M1): JEPA Score ↔ physical plausibility (CPU)
```bash
bash shells/run_B2.sh      # 같은 SPLIT 의 B1 측정이 끝나야 돎 (아니면 exit 3); complete quartet 이 0 이면 "판단 불가" exit 6
```
판정: `results/B2.json` 의 `verdict` (예 = 부호 검정 p < 0.05 이고 |AUROC − 0.5| ≥ 0.1 이고 두 방향이 같음),
자세한 값은 `results/B2_detail.json` (`pair_acc` + 95 % CI, `reward_sign`, condition 별, window 안 짝만의 정확도, pixel 통계 짝 정확도) 와 `results/B2_floor/floor.json`.

## 6. 결과 보는 곳
- **진행 상황 한눈에**: `runs/run_261105_jepa/PROGRESS.md` (shell 이 시작·끝날 때마다 갱신; 따로 5 분마다 갱신하려면 하네스 루트에서 `nohup python3 ps/progress.py runs/run_261105_jepa --every 300 > runs/run_261105_jepa/progress.log 2>&1 &`).
- `LOOP_RESULTS.md`: shell 이 끝날 때마다 `## B1 … — 예/아니오` 블록이 쌓인다 (결론 먼저).
- `results/B1.json`, `results/B2.json`, `results/B2_detail.json`, `results/B1_scores/…/{scores.jsonl,timing.csv}`, `logs/B*.log`.
- **B3·B4 는 아직 구현 없음**: `bash shells/run_B3.sh` 는 B2 가 예가 아니면 exit 5, 예여도 exit 4 ("아직 구현 없음").
  B2 가 예이면 다음 미팅에서 B3 (reward-weighted LoRA) 설계를 확정한 뒤 구현한다 (계획서 Block B3·B4).
- 결과를 바깥으로 가져갈 때: `idea_01/results/`, `LOOP_RESULTS.md`, `logs/` (score 파일은 수 MB).
