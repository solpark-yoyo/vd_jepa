# GEOPHYS (arXiv 2606.20707 v1) 재현이 안 된 이유 (2026-12-02, CPU·읽기만)

근거: 논문 HTML v1 본문·부록 A–B·D–E (그대로 읽음), 공식 repo `baselines/GeoPhys` @de81c332, 이미 저장한 feature (LikePhys DINOv2 는 전체 920 영상, 나머지는 n100) 로 CPU 재계산. GPU 실행 없음.
표기: [확인] = 우리 계산·코드로 봄, [추정] = 근거는 있으나 확인 못 함. 논문에서 '적지 않음' 은 본문·부록에서 못 찾았다는 뜻.

## 한 줄 결론

가장 큰 원인 세 가지 (확신 순): (1) LikePhys **짝 목록이 다름**: 우리 800 → 논문 650 = 위반 이름이 `invalid_` 로 시작하는 150 짝을 뺀 것 [거의 확인], (2) **pooling**: 논문은 "mean" 이라고 썼지만 숫자는 공식 code 의 **flat + hf** 와 맞음 [거의 확인], (3) **OR 정의**: argmax|z| 로는 나오지 않고 "하나라도 맞음 (라벨 사용)" 과 수치가 맞음 [추정]. IntPhys 2 는 n=100 이라 아직 판단 불가.

## 근거 1: 짝 목록 650 과 flat 로 DINOv2 LikePhys 가 맞춰짐 [확인]

DINOv2 L12 angcons, LikePhys 장면별 (논문: 100 45 100 92 93 81 60 89 100 61 62 60 → M.Avg 78.6). 650 = `viol` 이 `invalid_` 로 시작하지 않는 짝 (공식 800 중 15 종 × 10 = 150 짝 제외; 정확히 650).

| 설정 | 짝 | 장면별 | M.Avg | 논문과의 장면 평균 절대 차 |
|---|---|---|---:|---:|
| direct · mean (우리 실행과 같은 설정) | 800 | (n100 에서 74.7) | 66.6 | – |
| direct · mean | 650 | 100 70 100 88 54 81 44 77 100 54 70 52 | 74.3 | 9.9 |
| direct · flat | 650 | 100 48 100 90 96 77 63 87 100 52 67 47 | 77.2 | 3.6 |
| hf · mean | 650 | 100 70 100 83 32 77 36 69 100 52 68 63 | 70.9 | 13.4 |
| **hf · flat** | **650** | **100 50 100 90 94 81 60 87 100 56 62 58** | **78.3** | **1.5** |

- 650 짝에서 ball_collision · block_slide · pyramid 는 남는 위반이 `temporal_disorder` 뿐이라 100 이 되고, 그 장면들의 논문 값도 100·100·100 (DINOv2) 이며 다른 backbone 도 pyramid 100 (논문 CORnet-S ball_collision 80, VOneNet 90: 짝이 10 개라 10 % 단위와 맞음).
- hf · flat 는 4 개 설정 중 논문과 가장 가까운 것을 고른 것이라 선택 효과가 있음. 그래도 12 장면의 평균 절대 차가 1.5 %p (가장 큰 차이 5 %p: ball_drop 50 대 45, river 56 대 61) 이고 나머지는 2–3 %p 이내라 우연으로 보기 어려움.
- 우리 n100 의 DINOv2 74.7 은 800 전체 66.6 보다 높음: 같은 방식으로 100 짝을 300 번 뽑으면 표준편차 3.7 (54.9–81.0). 즉 100 짝 표본의 운.

## 비교표

| 항목 | 논문 (v1) | 공식 repo @de81c332 | 우리 실행 | 수치 영향 |
|---|---|---|---|---|
| LikePhys 짝 | "650 matched pairs" (Sec. 4.2); 어느 것을 뺐는지 적지 않음 | `data/likephys_pairs.json` 800 짝 (README Reproduce 표도 800) | 공식 800 에서 100 짝 층화 | 큼: DINOv2 hf·flat 800 → 650 에서 M.Avg 74.1 → 78.3 [확인] |
| IntPhys 2 짝 | 506 | 506 (Main) | 506 에서 속성별 25 짝 = 100 | n=100 이라 CI ±10 %p (우리 DINOv2 50.0 [40, 59], 논문 58.8 은 CI 안) |
| 100 짝 표본오차 | – | – | LikePhys M.Avg 표준편차 약 3.7 (DINOv2) | 중간 |
| OR | argmax_b \|z_b\| (Sec. 3.2) | detect.py/ensemble.py 에 OR 없음 (`by_cell` 투표만) | argmax\|z\|, z = δ/RMS | 아래 근거 2 |
| Majority | "≥3/4 agree", 2–2 처리 적지 않음 | 없음 | ≥3/4, 2–2 는 z 합 부호 | 작음–중간 (n100 2–2 비율 약 28 %) |
| backbone 층 | DINOv2 L12, DINOv3 L18/L12, CORnet-S IT/V1, VOneNet V1 (Sec. 3.2·4.2) | `READOUT` dinov2 12, dinov3 18, cornet IT, vonenet vone_block (backbones.py:20) | 논문과 같음 | – |
| VOneNet | "ResNet-50 with fixed Gabor V1", 사전학습 적지 않음 | 공식 checkpoint 가 안 열려 ResNet-50 ImageNet 을 끼움 (backbones.py 머리말) | 같은 방식; Gabor 채널 무작위 초기화는 seed 0 으로 고정 (공식은 고정 안 함) | V1 블록은 ResNet 가중치와 무관, 초기화 seed 차이 [추정 작음] |
| 신호 | DINO angcons, CORnet 속도 분산, VOneNet 가속도 (Sec. 3.2); IntPhys 2 는 적지 않음 | signals.py gram_signals (angcons = 각도의 std, speedstd, accel) | 같은 신호; IntPhys 2 도 같은 신호로 (우리 결정) | IntPhys 2 영향 큼 [추정] |
| pooling | "Spatial average-pooling … z̄_t" (Sec. 3) | flat·mean·cls 세 가지 저장; 기본 config 는 tok(토큰) 중심 | mean | 큼: hf·mean 70.9 → hf·flat 78.3 (650) [확인] |
| 전처리 | 적지 않음 | direct (224 강제 resize) · hf (256 → 224 crop) 둘 다 (backbones.py:47) | direct | 중간 (flat 에서 77.2 → 78.3) |
| frame | T 적지 않음 | 최대 60 frame (길면 k 칸마다), fps 무시 (backbones.py TMAX) | 공식과 같음 | – |
| 짧은 영상 NaN → 0 | – | 공식 투표는 NaN 을 0 (ensemble.vote_pairs) | 같음 (NaN member 24 개, LikePhys) | 공식 투표 행에만; 작음 [추정] |
| z 정규화 | "z-normalise it to z_b", 집합 적지 않음 | 없음 (투표는 member 별 scale 로 나눔) | δ/RMS (그 데이터 모든 짝; 부호 대칭이라 라벨 안 씀) | OR 81–85 (rms/std/MAD/장면별) 로 거의 같음; 중심화 (평균 빼기) 는 35 로 무너짐 |
| 평가 데이터로 선택 | 층: "held-out LikePhys validation split", 신호도 같음; split 크기·650 과 겹침 적지 않음 | config member 수 LikePhys 150 · IntPhys 2 130, calibrate.py `forward()` 는 짝 정답률을 올리는 member 를 하나씩 추가하는 기능 | – | 논문 값이 높게 나올 수 있는 요인 [추정] |
| M.Avg · ± | 정의 적지 않음 (본문: 11K bootstrap) | macro = 장면 평균 (ensemble.macro_micro) | macro | 작음 |

## 근거 2: OR 98.3 / 93.3

- argmax|z| 는 n100 에서 LikePhys 84.3 · IntPhys 2 57.0. z 의 척도를 바꿔도 (RMS·std·MAD·장면별) LikePhys 81.4–85.2, IntPhys 2 55–57. 650 짝만 (n100 중 80 짝) 에서도 argmax OR 은 설정에 따라 84.3–89.1.
- "하나라도 맞음" 은 98.0 · 89.0 (n100), 650 짝 부분집합에서 96.1–99.1. 논문 OR (98.3 / 93.3) 에 가깝고, 개별 backbone 정답률로 독립을 가정한 기대값도 99.5 / 94.5 로 비슷함.
- 다만 논문 글은 argmax 로 정의함. 숫자가 맞는 쪽이 라벨을 쓰는 상한이라는 관찰이며, 저자 code (공개 repo 에는 OR 이 없음) 가 없어 확정은 못 함 [추정]. 저자에게 물어볼 수 있는 점.
- IntPhys 2 에서 argmax OR 이 우연 근처인 것은 개별 backbone 이 우연 근처이기 때문.

## 근거 3: 공식 config 투표가 86.7 / 85.0 으로 높은 이유

- member 150/130 개가 여러 설정 (tok·mean·cls, window, post) 을 섞어 투표하고, `calibrate.py` 의 forward 방식은 짝 정답률을 직접 올리는 선택임. 공식 config 의 member·scale 을 어느 짝에서 골랐는지는 공식 문서에 없음 (README 211 줄의 held-out 은 사용자 짝에 대한 안내).
- 같은 LikePhys/IntPhys 2 짝에서 골랐다면 86.7/85.0 은 낙관적 값이고, 논문 본문의 단순 backbone 조합과 같은 실험이 아님.

## 단일 backbone 차이

- DINOv2 LikePhys: 74.7 (우리 n100, mean·direct) 대 78.6 (논문). 800 짝 전체의 같은 설정은 66.6 이므로 실제 차이는 짝 목록 (650) + pooling (flat) + 전처리 (hf) 로 78.3 이 됨.
- DINOv2 IntPhys 2: 50.0 (n=100, CI [40, 59]) 대 58.8. 같은 n100 에서 hf·flat 로 바꾸면 56.0. 표본이 작아 차이를 주장할 수 없음.
- DINOv3·CORnet-S·VOneNet 의 LikePhys 전체 짝은 아직 feature 가 없어 (n100 만) 확인 못 함. n100 의 650 부분집합에서는 hf·flat 로 78.8 · 84.0 · 66.8 (논문 80.8 · 78.2 · 77.6; n=80 이라 CI 넓음). VOneNet 은 66.8 로 논문보다 낮음 → 추가 원인 후보 (Gabor 무작위 초기화·noise).

## 논문 값에 맞추려면 바꿀 것과 GPU 비용

| 바꿀 것 | 재사용 | 남은 GPU 작업 |
|---|---|---|
| 짝 목록 650, hf·flat, DINOv2 (LikePhys) | 있는 feature 로 이미 확인 (78.3) | 없음 |
| DINOv3·CORnet-S·VOneNet LikePhys 전체 (650 짝) | LikePhys 920 영상 중 n100 에 쓴 171 개는 재사용, 나머지 약 750 개 | 실측: DINOv3 171 개 11 분 (NFS 정체 포함), CORnet-S·VOneNet 은 정상 구간 초당 약 2 개 → 정상 구간이면 합계 약 25–40 분 |
| IntPhys 2 506 짝 (1,012 영상 × 4 backbone; 그 중 200 은 재사용) | n100 의 200 개 | 영상이 10–12 초라 LikePhys 보다 오래 걸림, n100 실측 초당 1.4–2.1 개 기준 약 800 영상 × 4 → 약 30–40 분 |
| OR 정의 확정 | CPU | 저자에게 질문 (사용자 결정) |
| 공식 config 재생을 full 로 | 위 feature | 위와 같음 |

GPU2 는 지금 Physics-IQ pilot (예상 12-03 10:20 KST 까지) 이 쓰므로 위 작업은 그 뒤에만 가능. 코드는 `score.py` 에 이미 hf·flat feature 가 저장돼 있어 새 코드가 거의 필요 없고 (table 에 pooling·짝 목록 옵션만 추가), n100 기준 우리 규칙상 변경 시 Codex 리뷰가 필요.
