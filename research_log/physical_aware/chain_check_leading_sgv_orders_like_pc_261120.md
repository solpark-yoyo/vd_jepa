# 방법 사슬 대 code — VJS leading singular value 분석 (GT [보조 실험], 2026-11-20)

진입: `shells/<online|offline>/exp_add/vjs_phy/leading_sgv_orders_like_pc.sh` → 몸통 `others/physical_aware/leading_sgv_body.sh`, python `utils_local/physical_aware/sgv_order.py` (새), 결과 key = 실험 이름 (새 실험).

| GT 사슬 | code | 맞음 |
|---|---|---|
| Datasets: 실영상 OpenVid, unreal sim IntPhys 2 | `sgv_order pick --dataset openvid` (pilot_clips 이름 순 앞 10) · `--dataset intphys2` (Main metadata, 타당 n//2 · 위반 n−n//2, 그 안에서 pair 번호 1·2 를 반씩, seed 0; Codex r1) | ✓ |
| dataset 마다 영상 10 개 | `LS_N=10` (online·offline 같음) | ✓ |
| 영상마다 VJS (full) | `jepa_score.measure` (정확 VJS = Σ log max(σ, 1e-6), 모든 singular value), online T8 / offline T16, batch 인자, 잰 영상은 건너뜀 | ✓ |
| 영상마다 PC (physical ref metric) | `sgv_order clip` (VJS 와 같은 구간) → `physbench.videophy_eval --bench videophy` (공식 VideoCon-Physics) | ✓ |
| V-JEPA 2 의 singular value 전부 | measure `--save_sv 1` → `record/<ds>/vjs/sv/<id>.npy` (1024 개) | ✓ |
| 근사 VJS (top-k sgv) | `sgv_order table`: 저장한 sv 를 내림차순 → S_k = Σ_{i≤k} log max(σ_i, 1e-6), k = 1,2,4,…,512 (GPU 다시 안 씀) | ✓ |
| PC 로 줄 세운 순서 대 VJS·근사 순서의 차이 metric (탑티어 논문) | Kendall τ_b · Spearman ρ (EvalCrafter, CVPR 2024; VideoScore, EMNLP 2024 의 metric–사람 순위 상관), NDCG@3 (Järvelin & Kekäläinen, TOIS 2002) | ✓ (출처는 논문 본문 대조 권장) |
| 결과: dataset 마다 표 (행 = VJS · 근사 top-k, 열 = PC 순서 metric) | `eval/<ds>/sgv_order.{csv,json}`, 영상별 `sgv_videos.csv` | ✓ |

- **caption (Codex r4 로 바로잡음)**: 공식 VideoPhy 에서 PC prompt 는 `"Does this video follow the physical laws?"` 로 caption 을 쓰지 않고, caption 은 SA prompt (`"Does this video entail the description: {caption}?"`) 에만 들어감 (`utils_local/third_party/VideoREPA/evaluation/videophy/utils/prepare_data.py`). 이 실험의 표는 PC 만 쓰므로 IntPhys 2 의 고정 틀 caption 은 결과에 영향이 없음 → 아래 '한계·대안' 은 SA 를 쓸 때만 해당.
- (옛 설명) caption 이 없는 영상: VideoPhy PC 는 (영상, caption) 을 입력으로 받는다. OpenVid 는 공식 caption (`OpenVid-1M.csv`) 을 쓴다. IntPhys 2 는 caption 이 없어서 metadata 로 만든 고정 틀 `"A rendered 3D scene from the {game_name} test of object {condition} ({env})."` 을 쓴다 → **한계**: 영상 내용 설명이 아니라 시험 종류 설명이라 PC 가 덜 믿을 만함. 대안 (사용자 결정): ① captioner 로 caption 생성 (GPU·모델 추가), ② IntPhys 2 는 PC 대신 자기 label (Possible·Impossible) 을 기준 순서로 (2 단계 순서라 τ_b 가 거칠어짐).
- online·offline: online 4090 은 T8 batch 2 (약 25 분), offline H100 은 T16 batch 4. 시간 상한 `LS_MAX_HOURS` (넘으면 "중단", 같은 명령으로 이어서).
- 시험: `utils_local/check/tests/physical_aware/test_sgv_order.py` 3 개 통과 (top-1 근사가 PC 와 같은 순서면 τ_b·NDCG = 1, sv 내림차순·eps, 값 빠짐 → exit 3). `pick` 을 실제 두 dataset 에 CPU 로 돌려 10 개씩 확인. DRY_RUN online·offline exit 0.

- Codex r1 (MAJOR 3·MINOR 5) 반영: PC·sv 값 검사 (exit 2), score 는 있는데 sv 가 없는 영상 검사 (`svcheck`, exit 3 — measure 가 건너뛰므로), IntPhys 2 층화, NDCG 동점 기대값 (McSherry & Najork 2008), 정의 불가 τ 표시, 홀수 n, k·ndcg_k 범위, `_exp.sh` here-string → process substitution. 시험 6 개 통과.
- Codex r2 (gpt-6-astra xhigh): 0 CRITICAL · 0 MAJOR · 1 MINOR (`_cfg.sh` 의 `GPU_LOCK=${HOME}/tmp/gpu4090.lock`·`_runtime_env.sh` cache 가 workdir 밖). 고치지 않음: 그 lock 은 이 4090 을 쓰는 다른 실험·프로젝트와 함께 쓰는 공용 자물쇠라 workdir 안으로 옮기면 서로 못 봄. 모든 shell 이 함께 쓰는 공통 초기화라 이 단위만 바꾸지 않음.
- Codex r3 (gpt-6.1-terra · ultra): 0 CRITICAL · 2 MAJOR · 2 MINOR. 고침 — ① VJS 는 가운데 T/fps 초 (online 2 초·offline 4 초) 만 보는데 VideoPhy 는 영상 전체를 봄 → 새 `sgv_order clip` (CPU) 이 measure 가 기록한 frames 의 앞~뒤를 native fps 그대로 잘라 (libx264 crf 18, 다시 인코딩이라 화소는 아주 조금 다름) `record/<ds>/clips/` 에 쓰고 VideoPhy 는 그 구간 영상을 봄 (condition 에 `pc_window=vjs_clip`). 실제 영상으로 CPU 확인: OpenVid 2 개 → 96 frame (24 fps, 4 초), IntPhys 2 2 개 → 240 frame (60 fps, 4 초). ② 재개 때 영상 내용 지문 없음 → `sgv_order fp` 가 원본 sha256 을 `record/<ds>/video_sha.json` 에 적고 다시 돌릴 때 다르면 멈춤 (구간 영상도 clips.json 에 원본 sha 를 적고 대조). ③ MINOR: 표 단계가 실패하면 옛 표가 남던 것 → 표 단계 시작 때 옛 표를 지움 (CPU 로 매번 다시 만드는 표). 안 고침 — MINOR `GPU_LOCK` HOME (공용 lock). 시험 10 개 통과, DRY_RUN online·offline exit 0.
- Codex r4 (gpt-6.1-terra · ultra): 0 CRITICAL · **0 MAJOR** · 3 MINOR. 고침 — 구간 영상의 RGB 변환을 measure 와 같은 `jepa_score.videos.to_rgb` 로 (clips.json 지문에 적음), GPU lock 파일의 부모 폴더를 먼저 만듦, caption 은 PC 가 아니라 SA 입력임을 설명에 바로잡음. 시험 physical_aware 324 개 통과, 실제 OpenVid 2 개로 구간 자르기 다시 확인 (96 frame), DRY_RUN online·offline exit 0.
