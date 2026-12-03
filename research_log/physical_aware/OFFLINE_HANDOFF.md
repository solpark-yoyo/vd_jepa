# OFFLINE_HANDOFF — 주제 B (meeting 261105): JEPA Score 를 physical plausibility reward 로

Stage A (온라인 4090) 준비 상태, 2026-11-14 기준.
- **자리**: 하네스 `runs/run_261105_jepa/ideas/idea_01` (시나리오 2, `/ps-todo-to-flow` → `/ps-1st-build-idea`).
- **명령만 따라 하기**: [`../../QUICKSTART_H100.md`](../../QUICKSTART_H100.md) (H100 에서 받기 → image → B1 → B2 → 결과).
- **계획**: `refine-logs/EXPERIMENT_PLAN.md` (`/research-refine-pipeline` → `/experiment-plan`). Codex gpt-6-astra xhigh 3 round: 5.75 → 6.75 → 6.95, REVISE (B1·B2 는 믿을 만한 detector 시험, B3·B4 는 평가기·predictor 비교가 없어 READY 아님). `refine-logs/FINAL_PROPOSAL.md`, `REVIEW_SUMMARY.md`.
- **코드**: M0 (B1)·M1 (B2) 구현됨 (refine 반영: 방향 일치 판정, complete quartet, 짝 정확도 + CI, 위반 시점 대리값, 층화 부분 표본, B1 누적 시간 상한). JEPA-SCORE code 는 JEPA-OpenVid v1.4 `utils_local/jepa_score` 사본 (이 폴더만으로 돈다). M2 (B3)·M3 (B4) 는 **아직 구현 없음** (exit 4).
- **Codex 코드 리뷰**: experiment-bridge Phase 2.5, gpt-6-astra xhigh 2 round. 1 차 CRITICAL 0 · MAJOR 3 · MINOR 5 → 모두 고침; 2 차 MAJOR 2 · MINOR 2 → 고침 (2 round 상한이라 다시 리뷰받지 않음). `review-stage/code_review_round{1,2}.md`.
- **smoke**: 아래 5 절.
- **환경**: REUSE. H100 run image `aris-ps-run_20261114_jepa:h100` (JEPA-OpenVid 판, 같은 패키지) 를 그대로 쓴다 (사용자 2026-11-14 07:29Z). 4 절.
- **데이터**: IntPhys 2 를 온라인 서버에 받음, 오프라인 반입 전 (`DATA_MISSING`).

**한 줄 요약**: IntPhys 2 Main 1,012 video 마다 frozen V-JEPA 2 ViT-L 의 JEPA-SCORE 를 재고 (M0), 같은 scene 의 Possible 대 Impossible 을 부호 검정·AUROC 로 비교한다 (M1). 예일 때만 LoRA reward (M2), contrastive reward (M3) 로 간다.

## 1. 실행 방법
```bash
export PS_DATA_ROOT=<IntPhys2 상위 폴더> PS_HF_CKPT_DIR=<내 HF ckpt 폴더> B_PYTHON=<image python> CUDA_VISIBLE_DEVICES=0
bash RUN.sh smoke                      # CPU, 모든 shell DRY_RUN + 단위 시험
bash RUN.sh M0                         # = shells/run_B1.sh (GPU). 시험: SPLIT=Debug LIMIT_SCENES=2 bash RUN.sh M0
#   예산: B1_MAX_HOURS=18 (측정 폴더별 누적), 모자라면 N_SCENES=<n> SCENE_SEED=0 (condition 층화, 측정 전에 정함)
bash RUN.sh M1                         # = shells/run_B2.sh (CPU). 같은 SPLIT 의 B1 측정이 끝나야 돎 (아니면 exit 3)
DETACH=1 bash RUN.sh M0                # 백그라운드 (pid → runs.pid, 로그 logs/B1.log)
```
- 결과: `results/<TODO>.json` (verdict 예 | 아니오 | 실패 | 중단), `LOOP_RESULTS.md` 에 블록 덧붙임, B1 score = `results/B1_scores/<SPLIT>_T=16_fps=4/` (`scores.jsonl`, `timing.csv`), B2 상세 = `results/B2_detail.json`.
- 끊기면 같은 명령으로 다시 (잰 video 는 건너뜀). `FORCE=1` = 조건부 선행 판정 무시. `MODEL_KEY=<dir>` 로 가중치 폴더 직접 지정 가능.
- 환경 변수: `ORI_DIR` (없으면 이 폴더), `PS_DATA_ROOT` 또는 `IP2_ROOT`, `B_PYTHON`, `SPLIT` (기본 Main), `T`·`FPS`·`BATCH`, `DEVICE`, `LIMIT_SCENES`.

## 2. Milestone 표 (B_GPU_DESC = 4x H100 80GB 중 1 장, 상한 48 GPU-h)
| milestone | runs | est. GPU-h on H100 | success criterion | what a negative means |
|---|---|---|---|---|
| M0 (B1) | `full_vjs_measurable_intphys.sh`, Main 1,012 video | 1,012 × s16 / 3,600 (s16 미측정) | 두 집합 모두 video 별 score | data·decode·pipeline 문제 |
| M1 (B2) | `full_vjs_separates_phys.sh` | 0 (CPU) | 부호 검정 p < 0.05 이고 \|AUROC − 0.5\| ≥ 0.1 [가정] | 이 조건의 JEPA-SCORE 는 물리 위반을 못 가름 → M2·M3 멈춤 |
| M2 (B3) | `vjs_reward_lora_improves_phys.sh` (구현 없음) | 별도 | fine-tuning 후 plausibility 개선 | 원인 기록 (원리적 / 실용적) |
| M3 (B4) | `contrastive_vjs_beats_single_vjs.sh` (구현 없음) | 별도 | contrastive 개선 폭이 더 큼 | 차이 없음 |

## 3. 오프라인 서버에 있어야 하는 것
- data: `$PS_DATA_ROOT/IntPhys2/{Main,Debug}/{metadata.csv,Videos/}` ← HF `facebook/IntPhys2` (CC BY-NC 4.0, 평가 목적만). **DATA_MISSING**. license 때문에 내 HF (`ParkSol/aris-ps`) 에는 올리지 않았고 묶음에도 넣지 않았다. 오프라인 서버에서 따로 받는다 (예: 반입 경로에서 `hf download facebook/IntPhys2 --repo-type dataset --local-dir $PS_DATA_ROOT/IntPhys2`, 1,816,895,795 bytes: Main 1,012 · Debug 60 · HeldOut 344 mp4).
- 가중치: `ParkSol/ori_vd_jepa` 의 `ckpt/original_ckpt/vjepa2-vitl-fpc64-256` (`PS_HF_CKPT_DIR/ParkSol/ori_vd_jepa` 또는 HF 캐시, `model.safetensors` 가 있어야 함).

## 4. 환경
- target H100, base `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214`, python 3.10 / torch 2.9.0+cu126.
- **image 재사용**: `aris-ps-run_20261114_jepa:h100` (image id `sha256:7feac8e0…1ae6`, 41.8 GB = base + ddiff). 그 image 의 freeze (`env/run_20261114_jepa_h100.freeze.txt`) 와 requirements.txt 대조 → `env/ENV_CHECK_reuse_h100.json` **OK** (av 17.1.0, pytest 9.2.0, numpy 2.2.6, safetensors 0.8.0, pillow 12.0.0). base 만의 대조 `env/ENV_CHECK.json` 은 MISSING_ONLY (av, pytest).
- 반입: HF `ParkSol/aris-ps` 의 `ddiff/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz` (131,833,250 bytes, sha256 `4dfa106c401deee1eaa77ebf899301aea61c387bd9f98ebc86c3920728fa7f3b`; 같은 파일이 묶음 밖 `runs/run_261105_jepa/env/h100/` 에도 있음) → 같은 base 가 있는 오프라인 서버에서 `sha256sum -c <tar>.sha256` → `ddiff load <tar>` → 그 container 안에서 `B_PYTHON=/ddiff-base/py3.10-torch2.9.0/.venv/bin/python bash RUN.sh M0`. JEPA-OpenVid 를 이미 반입했다면 같은 image 이므로 다시 load 할 필요 없음.
- `runs/run_261105_jepa/env/h100/Dockerfile` = 재사용 image 의 Dockerfile 사본, `Dockerfile.unbuilt_run_261105` = 이 run 용으로 만든 같은 내용 (build 하지 않음).
- requirements.txt: numpy, av, safetensors, pillow, pytest (JEPA-OpenVid run image 와 같은 묶음).
- H100 base 의 `/root/.local/bin/env` (uv script) 문제: `shells/_todo_common.sh` 에 `env()` 함수 (`/usr/bin/env` 호출) 를 두어 피함. 재사용 image 안 DRY_RUN 에서 `env` 가 정상 출력됨.

## 5. smoke 결과
- image 안 (H100 재사용 image `aris-ps-run_20261114_jepa:h100`, python 3.10 / torch 2.9.0+cu126, `PS_IMAGE=… bash ps/in_image.sh bash RUN.sh smoke`): **pass**. DRY_RUN exit B1 0 · B2 3 · B3 3 · B4 3 (선행 결과 없음이 정상), 단위 시험 33 passed · 2 skipped · 2 deselected (jepa_score 25 + todo261105 8).
- CPU 실측 (image 밖, env vd, 진짜 V-JEPA 2 ViT-L 가중치, Debug 1 scene = 4 clip, T = 2): `full_vjs_measurable_intphys.sh` exit 0 (score 4 개, clip 당 770–963 s — 다른 작업으로 붐빈 CPU), `full_vjs_separates_phys.sh` exit 0 (`B2_detail.json` 표준 JSON, floor 진단 Spearman 1). 판정 값은 1 scene 이라 의미 없음. 같은 SPLIT 의 B1 이 없으면 B2 가 exit 3 으로 멈추는 것도 확인.
- Debug coverage (T = 16, 4 fps, center): 30 짝 중 추정 위반 시점이 두 window 안 19 · 뒤 4 · 뚜렷한 차 없음 7.
- B1 GPU 실측: **안 함**. 4090 에 다른 사람의 compute process 가 계속 있어 30 분 규칙으로 GPU 를 얻지 못함 → **오프라인 M0 가 첫 GPU 실행** (먼저 Debug 시험으로 clip 당 시간·peak VRAM 확인).

## 6. 알려진 위험
- 물리 위반 사건이 center window (10.6 s 중 가운데 약 4 s) 밖일 수 있음.
- IntPhys 2 license → B3·B4 학습에 쓰지 않음 [사용자 확인 필요].
- B3·B4 설계·지표 미정.

## Details
- 갱신: 2026-11-14 (2-4 ~ smoke).
