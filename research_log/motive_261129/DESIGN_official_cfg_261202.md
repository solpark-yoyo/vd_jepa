# Data curation 실험 — 공식 권장 생성 config 로 다시 (설계 초안, 2026-12-02)

결정 (사용자 12-02 16:27 KST): 생성 = Wan2.2-TI2V-5B 모델 카드의 diffusers 예시 그대로 — 704×1280, 121 frame, 24 fps, 50 step, guidance 5.0, 기본 scheduler (UniPC, flow_shift 5.0), 공식 중국어 negative prompt, VAE fp32.
근거: 352×640×81 은 base 영상이 뚜렷이 깨짐 (육안 38–45/50), 480×832 도 권장이 아님 (SANITY_261202.md, 모델 카드 README 99·166–185 행). 352×640 결과는 지우지 않고 보존 (경로 res=352x640x81/fps=16 그대로).

## 1. arm
base · full FT · random · motion mag · MOTIVE · MOTIVE w/o MM · V-JEPA feat · WMReward · VoE. V-JEPA feat·WMReward·VoE 는 FT 구간 (clip 처음 5.04 초) 점수판. 핵심 5 = base · random · MOTIVE · WMReward · VoE.

## 2. 고정해야 할 것과 제안
| 항목 | 제안 | 근거·미정 |
|---|---|---|
| FT 입력 | 생성 config 에 맞춤 (704×1280, 121 frame, 24 fps, clip 처음 5.04 초) 을 기본으로 시험; 48 GB 안에 안 들어가면 아래 대안 | latent 31×44×80, transformer token 27,280 (352×640: 4,620, 480×832: 8,190). 시간·메모리는 실측 전 |
| 대안 (들어가지 않거나 너무 오래 걸리면) | A: FT 는 480×832×81 로 (논문 FT 해상도), 생성만 704×1280×121. B: frame 을 줄임 (예 49). 어느 것이든 arm 공통 | 논문 (§4.1) FT 해상도는 480×832. 해상도 불일치는 FT 가 여러 해상도의 LoRA 로 일반화해야 한다는 가정 |
| 점수 구간 (VoE·WMReward·V-JEPA) | 처음 5.04 초 (121/24). 준비된 ft_window 는 5.0625 초 (81/16) 이라 0.02 초 다름 → code 상수를 일반화해야 함 | ftwin clip 은 5.0625 초로 자르는 중. 5.04 초는 그 안에 포함되므로 앞부분만 쓰거나 새로 자름 |
| MOTIVE gradient·flow | 해상도 무관하게 선택하는 방법이 아님. (a) 지금 352×640 선택을 재사용 (표에 표시), (b) 480×832×81 (논문 크기) 에서 다시 계산 | (b) 는 latent·flow·gradient 1,050 clip 이 다시 필요 — 4 절 |
| 선택 재사용 | random·motion mag·V-JEPA·WMReward·VoE 는 해상도와 무관하게 재사용 가능 (motion mag 는 flow 해상도에 따라 순위가 다를 수 있음 → 재사용이라고 표시) | |
| eval | VideoPhy 앞 50 prompt × 생성 seed 0 (지금과 같음), 영상은 704×1280 → 평가기 입력 resize 는 평가기가 함 | 평가기 (videocon_physics 등) 는 공식 전처리 |
| FT 설정 | LoRA r16, lr 1e-5, AdamW, 100 clip × 5 = 500 step (full FT 1,000 × 5 = 5,000) — 지금과 같음 | full FT 는 길이 문제 (4 절) |

## 3. 새 config 전용 출력
data key 앞부분을 `cfg=official_704x1280x121_24fps/` 로 따로 둬 기존 `cfg=a6000_12h/` 와 섞이지 않게. 생성 설정 key = `vpfirst50_seed0_704x1280x121_fps24_nfe50`. 기존 결과 폴더는 건드리지 않음.

## 4. 시간 추정 (A6000 1 장; **짧은 실측 전이라 추정**)
- 생성 704×1280×121: 모델 카드는 4090 에서 "9 분 미만" (720P 5 초). A6000 Ada 에서 영상당 약 10–15 분으로 가정 → 50 prompt = 8–12 h / arm, 5 arm 42–62 h, 9 arm 75–110 h. (지금 480×832 실측은 115–234 s/영상이었음.)
- LoRA FT: token 이 5.9 배라 step 당 수십 초로 가정 (실측 필요) → 500 step 3–8 h / arm.
- latent (VAE 121 frame 704×1280): clip 당 수십 초 — 선택된 clip 만 만들면 5 arm 합집합 400–500 clip.
- **실측 계획 (GPU3 지금 작업 뒤)**: 생성 1 영상 (시간·peak), FT 1 step (시간·peak, gradient checkpointing on). 실측 결과를 여기에 적고 1·2 절을 확정.

## 5. 실행 순서 (GPU3 한 장, Codex 2 round 뒤)
1. code 변경 (T=121·fps=24·704×1280 을 body·latents·ft_window·table 등에서 처리, 선택 재사용 SEL_FROM) → Codex 2 round.
2. 시간 실측 → 사용자에게 5 arm / 9 arm 끝 시각 보고 → 승인된 범위만 실행.
3. base 생성 + random·MOTIVE·WMReward(FT 구간)·VoE(FT 구간) FT·생성·채점 → 표. 이어서 승인되면 나머지 arm, FT seed.
4. seed 추가 (random·MOTIVE × 2) 도 새 config 로 다시 계산.
