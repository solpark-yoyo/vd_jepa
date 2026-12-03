# OFFLINE_HANDOFF — JEPA-OpenVid (V-JEPA 2 JEPA-SCORE 로 OpenVid-1M real video 의 major·minor 구분)

Stage A (온라인 4090) 준비 상태이다. 2026-11-14 15:00 (KST) 기준이며, 아직 끝나지 않은 항목은 그렇게 적었다.
- **자리**: 하네스 `runs/run_20261114_jepa/ideas/idea_01`. `/ps-select-ideas` 가 고른 idea 가 아니라 연구자가 직접 정한 실험이고, run_20261113 과 따로 새 run 에 넣었다 (2026-11-14 연구자 결정).
- **계획**: ARIS `/experiment-plan` 형식 (`refine-logs/EXPERIMENT_PLAN.md`). `/idea-discovery` 와 `/research-refine-pipeline` 은 거치지 않았다. 그래서 `refine-logs/FINAL_PROPOSAL.md` 는 없다. 문제와 method 는 `IDEA.md`, `docs/research_contract.md`, 계획서의 Problem · Method Thesis 에 있다.
- **코드**: 구현 완료. 순수 torch V-JEPA 2 (`utils_local/jepa_score/vjepa2_torch.py`) 에 진짜 ViT-L 가중치를 넣고 온라인 서버 CPU 에서 대조했다 (2026-11-14): 만든 clip 과 pilot clip 모두, env vd (python 3.10, torch 2.5.1) 와 fallback image t35-v41 (python 3.13, torch 2.9.0) 의 model 입력과 embedding 이 같고 (차이 0), 공식 HF `VJEPA2Model` (transformers 4.57.6) 과도 같다.
- **Codex 코드 리뷰**: 하지 않았다 (Codex 는 연구자가 요청할 때만 쓴다).
- **smoke**: pass. run image `aris-ps-run_20261114_jepa:h100` 안에서 27 passed, 2 skipped (2026-11-14 14:36 KST, 6 절).
- **환경**: BUILD. target 서버 H100 (python 3.10, torch 2.9.0) 에는 완성 image 가 없어서 run image `aris-ps-run_20261114_jepa:h100` 을 base 위에 만들었다 (2026-11-14, ddiff tar 까지. 올리지는 않았다. 4 절).
- **데이터**: 표본 1,000 clip 을 온라인 서버에 받았다 (10.09 GB, 실패 0, 모두 읽힘). 오프라인 서버로 옮기는 것은 아직이다 (3 절).
- **온라인 기능 확인 (4090)**: GPU 를 쓰지 않는 부분은 통과했다 (위 코드 대조, 단위 시험). T 별 clip 당 시간과 peak VRAM 은 GPU 가 30 분 연속 비기를 기다리는 중이다. 그 결과 또는 오프라인 M0 가 채운다.

오프라인 서버에서는 `bash RUN.sh M0` 부터 순서대로 실행한다. 계획서 Run Order 의 M4 (B5, NICE-TO-HAVE) 는 구현 전이다. `RUN.sh` 는 smoke, M0–M3 만 받는다.

- 계획: `refine-logs/EXPERIMENT_PLAN.md`, tracker: `refine-logs/EXPERIMENT_TRACKER.md`
- 계약: `docs/research_contract.md`

**한 줄 요약**: 학습은 없다. OpenVid-1M 무작위 표본 clip 마다 frozen V-JEPA 2 ViT-L 의 JEPA-SCORE (평균 token embedding 의 입력 Jacobian 에 대한 Σ log σ) 를 재서 major (상위) 와 minor (하위) 를 가른다. 그 순서가 재현되는지, pixel 통계로 설명되는지, 같은 clip 의 시간 구조를 깨면 낮아지는지를 사전에 정한 기준으로 본다.

## 1. 실행 방법

```bash
bash RUN.sh smoke        # CPU, 전경, 1 분 안팎
bash RUN.sh M0           # 이후 M0 → M1 → M2 → M3 순서. nohup 백그라운드
```

| 항목 | 위치 |
|---|---|
| pid 기록 | `runs.pid` (`<pid> <milestone> <시각>`) |
| 로그 | `logs/<M>.log` (다시 시작하면 이어 쓴다) |
| 결과 | `results/<M>.json` (`status`: running → done / failed / stopped, `criteria`: 기준마다 값과 pass. pass 가 null 이면 재지 못한 것) |
| M1–M3 의 clip 수 | `results/budget.json` (M0 가 쓴다. `results/M0.json` 의 `budget` 과 같은 내용) |
| video 마다 걸린 시간·peak VRAM | `results/timing_all.csv` (run 폴더마다의 `timing.csv` 를 모은 것) |
| clip 별 score·분석 | `workdir/jepa_score/videos=jepa_sample/vjepa2-vitl-fpc64-256/<조건>/` (`scores.jsonl`, `timing.csv`, `analysis/`), 사본 `results/workdir/` |
| major·minor 그림 | `results/M1_topk/` (sheet png, gif, 순위 csv) |

**옵션**

| 옵션 | 용도 |
|---|---|
| `--fg` | 전경 실행 |
| `--force` | M0 통과 확인만 건너뛴다 (M1–M3) |
| `이름=값` | 설정 바꾸기. 예: `N_MAIN=500 N_SUB=100` (clip 수), `JAC_CHUNK=32`, `GPUS="0 1"`, `DRY_RUN=1` (명령만 출력) |

**운영 규칙**

- 끊기면 같은 명령으로 다시 실행한다. 끝난 clip 은 건너뛴다.
- 멈추려면 `runs.pid` 의 pid 를 kill 한다. 그 아래 process 가 모두 끝나고 status 가 stopped 가 된다 (kill -9 여도 몇 초 안에 그렇게 된다).
- 한 번에 milestone 하나만 돈다. M0–M3 중 하나가 돌고 있으면 새로 시작하지 않는다 (exit 4). 같은 container 안에서 시작한 것만 알아챈다.
- M1–M3 는 M0 가 통과한 뒤에만 시작한다 (exit 5, `results/M0.json` 의 `gate`).
- M2 와 M3 는 비교할 원본 (T = 16, 앞 N_SUB clip) 이 없으면 그것부터 잰다. M1 이 이미 쟀으면 건너뛴다.
- RUN.sh 가 읽는 환경 변수는 `PS_DATA_ROOT`, `B_PYTHON` (없으면 `python3`), `CUDA_VISIBLE_DEVICES`, `B_MAX_GPU_HOURS_PER_IDEA` (없으면 48) 이다. 가중치는 `ps/ckpt_path.py` 로 repo_id 에서 연다.
- GPU 는 받은 `CUDA_VISIBLE_DEVICES` 를 그대로 쓴다 (GPU 하나에 shard 하나). 다른 작업을 기다리거나 양보하지 않는다.
- **clip 수 규칙**: M0 가 잰 clip 당 시간으로 M1–M3 의 GPU 시간을 예상한다. 상한에서 이미 쓴 시간을 뺀 것의 95 % 를 넘으면 N_MAIN 과 N_SUB 를 같은 비율로 줄인다. 표본 목록은 무작위 순서이므로 앞 n 개도 무작위 표본이다.
  - 줄인 수는 `results/budget.json` 에 적고 M1–M3 가 그 값을 쓴다. 명령줄에 `N_MAIN`, `N_SUB` 를 주면 그 값이 우선한다.
  - M1–M3 중 하나가 시작된 뒤에는 M0 를 다시 돌려도 이 파일을 바꾸지 않는다. 쓴 시간에 본 측정이 들어가 있어서 다시 계산하면 수가 줄기 때문이다.
  - 줄인 수가 0 이면 (남은 시간에 clip 하나도 들어가지 않음) M1–M3 는 시작하지 않는다 (exit 5). `--force` 로도 건너뛰지 않는다.

## 2. Milestone 표 (B_GPU_DESC = 4x H100 80GB 중 1 장, 상한 48 GPU-h)

| milestone | runs | est. GPU-h | success criterion | what a negative means |
|---|---|---|---|---|
| smoke | CPU 단위 시험 (작은 무작위 V-JEPA 2, 만든 mp4) | 0 | 실패 0 | 코드 결함 → 고친 뒤 다시 |
| M0 | (1) 온라인에서 만든 기준 (`configs/ref_*.npz`) 과 대조: CPU 와 GPU<br>(2) 표본 clip census<br>(3) 앞 clip 의 T = 8·16 시간과 peak VRAM, JAC_CHUNK 8 대 32, BATCH 2 대 1, 변형 4 개가 도는지 | clip 당 시간에 따름 (30 분 안팎 예상, 측정 전) | (1) frame 과 model 입력이 같고 embedding max\|Δ\| ≤ 1e-3 (CPU), ≤ 1e-2 (GPU)<br>(2) 읽히는 clip ≥ 99 %<br>(3) non-finite 0, eps 아래 singular value ≤ 1 | (1) 실패 → 이 환경의 decode 나 수치가 온라인과 다르다. M1 전에 멈춘다.<br>(2) 데이터 반입을 다시 한다.<br>(3) T = 16 이 GPU 에 안 들어가면 그것도 결과다 (T 를 줄일지 정한다) |
| M1 | 표본 N_MAIN clip (계획 1,000), T = 16 → major·minor 그림, nuisance, eps 바닥 | N_MAIN × s16 / 3600 | B1: 측정 성공률 ≥ 99 %, non-finite 0, eps 아래 값 ≤ 1<br>B2 (수치): JAC_CHUNK 사이 max\|Δ\| ≤ clip 간 SD 의 1 %<br>B3: pixel 통계만의 5-fold CV R² < 0.5, \|ρ(score, png_bpp)\| < 0.7 | B1 실패 → 이 T 에서 exact Jacobian score 를 쓸 수 없다.<br>B3 실패 → "JEPA-SCORE 는 video 에서 주로 complexity 를 따른다" 로 보고한다 (Anti-claim) |
| M2 | 앞 N_SUB clip (계획 200) × reverse·shuffle·freeze·hflip | 4 × N_SUB × s16 / 3600 | B4: reverse 의 Δ < 0 비율 ≥ 0.65 (95 % CI 하한 > 0.5), shuffle ≥ 0.8, 두 변형의 \|Δ\| 중앙값 > hflip 의 것 | orig ≈ reverse ≈ shuffle → 겉모습 density 일 뿐이다.<br>shuffle ≪ orig 이고 reverse ≈ orig → 시간 연속성만 본다.<br>freeze > orig 가 다수 → 정지·단순 편향 (reward 로 나쁘다) |
| M3 | 앞 N_SUB clip × {window = start, T = 8} | N_SUB × (s16 + s8) / 3600 | B2: window 사이 Spearman ρ ≥ 0.8, T 사이 ρ ≥ 0.7 | window 사이 ρ 가 낮다 → score 는 clip 이 아니라 뽑힌 frame 의 성질이다.<br>T 사이 ρ 가 낮다 → T = 16 으로 고정하고 그 사실을 보고한다 |

- s16, s8 = T = 16, 8 에서 clip 하나에 걸리는 초. **아직 측정값이 없다.** M0 가 `results/M0.json` 의 `projected_gpu_hours` 와 `budget` 에 적는다.
- 순서: M0 → M1 → M2 → M3. 기준을 넘지 못하는 것은 실험의 결과이지 실행 실패가 아니다 (`status` 는 done, `criteria` 의 pass 가 false).

## 3. 서버에 미리 있어야 할 것

**사전학습 가중치 (repo_id 로 연다)**

| repo_id | 쓰는 곳 | 비고 |
|---|---|---|
| `ParkSol/ori_vd_jepa` | V-JEPA 2 ViT-L fpc64-256 (M0–M3) | `ckpt/original_ckpt/vjepa2-vitl-fpc64-256/` 의 `config.json`, `model.safetensors`, `video_preprocessor_config.json` 만 읽는다. 순수 torch 구현으로 연다 (transformers 불필요). |

- **CKPT_MISSING**: 없음.

**데이터 (`$PS_DATA_ROOT` 기준)**

| 경로 | 내용 | 출처 |
|---|---|---|
| `openvid_jepa_sample/sample_seed=0.csv` | 표본 목록 (`video` 열의 순서대로 잰다) | `shells/jepa_score/online/00_sample.sh` 가 OpenVid-1M.csv 에서 만든다 |
| `openvid_jepa_sample/<video>` | 목록의 clip (mp4) | HF dataset `nkp37/OpenVid-1M` 의 zip 에서 온라인 서버가 `shells/jepa_score/online/00b_fetch.sh` 로 받는다 (clip 하나씩 HTTP range, 크기·CRC32 확인, sha256 을 `research_log/jepa_openvid/fetch/fetch_log.csv` 에 기록). 2026-11-14 에 1,000 개를 모두 받았다 (10.09 GB, 13 분 36 초, 실패 0). 온라인 census: 없는 clip 0, 읽히지 않는 clip 0, T = 16 window 보다 짧은 clip 0, 8 bit 초과 0. **아직 오프라인 서버에 없다.** |

- `configs/ref_made.npz` = 온라인 서버 env vd (python 3.10, torch 2.5.1) 의 CPU 에서 진짜 가중치로 만든 기준값 (만든 clip). 2026-11-14 에 넣었다.
- `configs/ref_clip0.npz` = 표본 목록의 첫 clip (`cdUTLkNc0po_1_0to1022.mp4`, 1280x720) 의 기준값. 2026-11-14 에 같은 방법으로 넣었다 (공식 transformers 4.57.6 class 와 token 차이 0).
  - 기준값 파일이 없으면 M0 는 그 대조를 건너뛰고 `results/M0.json` 의 criteria 에 재지 못한 것 (pass null) 으로 남긴다. gate 는 막지 않는다.
  - 만드는 명령 (온라인 env vd, CPU): `python -m utils_local.jepa_score.vjepa2_torch --model_key <가중치 폴더> --ref_out configs/ref_made.npz`. `configs/ref_clip0.npz` 는 같은 명령에 `--video <표본 목록의 첫 clip>` 을 더한다.

## 4. 환경 판정

- **BUILD**. target 서버 = H100 (`ps/config.env` 의 `TARGET_SERVER`, 하네스 기본값). base `junwha/ddiff-base:cu12.4.1-py3.10-torch-251214`, python 3.10 / torch 2.9.0+cu126 (`/ddiff-base/py3.10-torch2.9.0/.venv/bin/python`), 완성 image 없음.
  - 그래서 이 run 의 run image `aris-ps-run_20261114_jepa:h100` 을 base 위에 div_prf 형식으로 만든다 (`ps/stage_a.sh` 3.5–3.6: make_dockerfile → build → 그 image 안 smoke → `ddiff diff` tar, `runs/run_20261114_jepa/env/h100/`). 오프라인에서는 같은 base 위에 `ddiff load` 한 뒤 그 container 안에서 `ps/stage_b.sh run_20261114_jepa` 를 돌린다.
  - 2026-11-14 에 만들었다: image 는 base 에 av 17.1.0, safetensors 0.8.0, pytest 9.2.0 을 더한 것이고, `ddiff diff` tar 는 `runs/run_20261114_jepa/env/h100/aris-ps-run_20261114_jepa-h100.ddiff.tar.gz` (131,833,250 bytes) 이다. 올리지는 않았다.
- `requirements.txt` = numpy, av, safetensors, pillow, pytest. torch 계열은 base 가 준다 (하네스 규칙). transformers 와 torchvision 은 필요 없다.
- `env/ENV_CHECK.json` (base 의 패키지 목록과 대조): MISSING_ONLY. base 에 없는 것은 av 와 pytest 이고 둘 다 run image 에 있다. 충돌은 없다.
- target 조합 (python 3.10 + torch 2.9.0) 은 서버 밖 CPU 에서 확인했다: python 3.10.20, torch 2.9.0, av 17.1.0, numpy 2.2.6, pillow 12.3.0 에서 단위 시험 26 passed + 2 skipped (transformers 4.57.6 을 더하면 28 passed), 작은 무작위 모델로 idea 폴더 모양에서 smoke → M0 → M1 → M2 → M3 (M0 의 기준값은 python 3.10 + torch 2.5.1 에서 만든 것: frame 과 model 입력이 같고 embedding max\|Δ\| 0), 실행 중 kill 뒤 이어 하기 (2026-11-14).
- B300 으로 바꾸면 완성 image t35-v41 을 그대로 쓸 수 있다. 필요한 패키지가 모두 있고 (av 17.1.0, numpy 2.4.4, pillow 12.2.0, safetensors 0.8.0, pytest), 6 절의 smoke 가 그 image 에서 통과했다.

## 5. Codex 코드 리뷰 요약

- 하지 않았다 (Codex 는 연구자가 요청할 때만 쓴다). 대신 단위 시험 28 개와, 진짜 가중치로 한 공식 HF class 와의 대조가 있다 (맨 위 상태 요약의 "코드" 항목).

## 6. Smoke 결과

- **pass** (2026-11-14 14:36–14:37 KST, 온라인 서버). run image `aris-ps-run_20261114_jepa:h100` 안에서 `ps/stage_a.sh` 3.6 과 같은 명령 (`bash ps/in_image.sh bash RUN.sh smoke`, python 3.10.12) 으로 단위 시험 **27 passed, 2 skipped** (54 s), `results/smoke.json` 의 status done. 건너뛴 2 개는 transformers ≥ 4.53 이 있어야 하는 공식 class 대조이다.
- 같은 image 에서 처음 (13:5x KST, code v1.3) 은 2 failed 였다. H100 base image 는 PATH 맨 앞의 `/root/.local/bin/env` 가 uv 의 PATH 설정 script 라 `env X=1 명령` 이 아무것도 실행하지 않는다. v1.4 에서 shell 이 bash 함수 `with_env` 를 쓰게 고쳤고, 시험은 그 `env` 를 PATH 맨 앞에 두고 돈다.
- 그 전에 fallback image `vd-motion-loss:t35-v41` (python 3.13.14) 에서도 통과했다 (13:16 KST, v1.3: 26 passed, 2 skipped). 온라인 서버 env vd (python 3.10, torch 2.5.1, transformers 4.57.6) 에서는 v1.4 로 29 passed.
- 서버 밖 CPU 에서 확인한 것: 단위 시험 (python 3.10 + torch 2.5.1: 28 passed, python 3.13 + torch 2.9.0: 26 passed + 2 skipped, python 3.10 + torch 2.9.0: 26 passed + 2 skipped) 과, 작은 무작위 모델로 smoke → M0 → M1 → M2 → M3 를 idea 폴더 모양에서 끝까지 돌린 것 (기준값은 python 3.10 + torch 2.5.1 에서 만들고 실행은 python 3.13 + torch 2.9.0 과 python 3.10 + torch 2.9.0), 백그라운드 실행, 실행 중 kill 뒤 이어 하기.

## 7. 알려진 위험

- **clip 당 시간을 모른다**: T = 16 의 Jacobian 은 출력 1,024 차원 × 입력 16 × 3 × 256² 이다. clip 하나에 분 단위가 걸릴 수 있어서 계획한 clip 수 (1,000 + 800 + 400) 가 48 GPU-h 에 안 들어갈 수 있다. 그때는 위의 clip 수 규칙이 줄인다.
- **run image 의 명령**: H100 base image 는 PATH 의 `env` 가 uv script 이다 (6 절). code 는 v1.4 부터 `env` 를 쓰지 않는다. 오프라인에서 손으로 명령을 칠 때도 `env X=1 …` 대신 `X=1 …` 이나 `export` 를 쓴다.
- **표본 clip 의 모양**: 1,000 개 모두 색 tag 가 없는 8-bit yuv420p 이다 (codec mpeg4 964, h264 36). 크기는 1920x1080 659, 1280x720 284, 정사각형 (512x512 33 등) 약 4.5 %, fps 는 29.97 이 485, 23.976 205, 25 204 등으로 섞여 있다. 정사각형 clip 은 center crop 에서 잘리는 비율이 다르고, fps 가 달라도 4 fps 로 뽑는다. nuisance 분석 (R105) 에서 크기·fps 별로 본다.
- **메모리**: J 는 float32 로 12.0 GiB 이고 shard 마다 RAM 에 둔다. GPU 메모리 사용량은 아직 재지 않았다 (온라인 4090 확인이 GPU 대기 중, 다른 연구원의 학습이 GPU 를 쓰고 있다).
- **GPU 수치**: 기준값은 CPU 에서 만든다. GPU 대조의 허용치 1e-2 는 측정 없이 정한 값이다. 넘으면 M1 전에 멈추고 값을 보고한다.
- **색과 resize**: frame 은 stream 의 색 tag (matrix, range) 대로 RGB 로 바꾸고 resize 는 uint8 로 한다. 시험한 8-bit yuv420p stream (BT.601·BT.709, limited·full range) 에서는 PyAV 15 와 17 이 같은 byte 를 낸다. 진짜 OpenVid clip 은 M0 의 `ref_clip0` 대조가 확인한다. 8 bit 를 넘는 stream 은 두 판의 chroma 보간이 달라서, census 가 그 수를 `more_than_8_bits` 로 보고한다.
- **짧은 clip**: 한 window (T × frame 간격) 보다 짧은 clip 은 끝 frame 이 반복된다. census 가 그 수를 보고한다 (표본 목록은 window 가 들어가는 clip 만 뽑는다).
- **범위 한정**: ViT-L, 256², real video 만 다룬다. 결론은 "JEPA-SCORE 의 순서와 시간 민감도" 까지이고 물리 타당성 label 과의 비교는 계획의 B5 (선택) 이다.
