# 261124 meeting · 2. TODO list — 주제 B (서버 쪽 구축 기록, 2026-11-19)

<details><summary>Details: 범위·규칙</summary>

- 이번에 만든 것: B20 · B21 · B24 (첫 지시) + B26 · B28 (사용자 답 11-19 22:13 KST: "rejection sampling 어어, 2번의 vram작게 사용해서 근사 하지. 3번 가자"). B22·B23·B25·B27 은 만들지 않음.
- 바탕 모델 Wan2.2-TI2V-5B (LoRA 없음). GPU 는 아직 안 돌림 (bash -n · DRY_RUN · CPU pytest 까지).
- shell 두 벌: `shells/online/physical_aware/run_B2x.sh` (4090, conda vd, 작은 config) · `shells/offline/physical_aware/run_B2x.sh` (H100 80 GB, 본 config). 몸통 `shells/others/physical_aware/B2x.sh` (+ `_gen_rank_frame.sh`, `_stage.sh`).
- 출력 (11-19 규칙): `workdir/<online|offline>/exp_main/Wan2.2-TI2V-5B-Diffusers/<method>/…/{results,eval,record}`. 새 method 이름 (학습 없음) `vjs_rank` (B20·B21·B28) · `bon_base`·`bon_wmreward`·`bon_vjs` (B24) 를 `shells/others/_paths.sh`·`utils_local/common/wd_layout.py` 에 더함. B26 은 method 가 아닌 분석이라 `workdir/_analysis/physical_aware/B26/`.
- 모두 batch 인자 + 같은 명령으로 이어 하기, 설정이 다르면 섞지 않고 멈춤, kill·Ctrl-C = "중단" (단계의 process group 에 신호 전달).
- 열린 질문 기본안: rejection sampling = Best-of-N (사용자 확인), 경량화 = 저VRAM VJS 근사 (B26, 사용자 확인), GRPO = triplet DB 까지 (B28, 학습은 안 함).
</details>

<details><summary><b>B20: 생성 영상 VJS 측정·상하위 선별</b> (실험 구축) ○ code·리뷰 (4 round) 끝, GPU 대기</summary>

- 보이고자 하는 바: 같은 prompt 를 여러 seed 로 만든 영상에서 정확 VJS 순위 → prompt 안 상위·하위 k 목록 (B21·B28 의 입력)
- 설정: online VideoPhy 앞 2 prompt × seed 8, 256×448×17, 20 step, VJS T8 s2, 상위·하위 2 / offline `prompts_vp10.txt` 10 × seed 100, 480×832×97, 50 step, VJS T16 s6, 상위·하위 10
- code: `utils_local/physical_aware/b20_rank.py`; 결과 `vjs_rank/eval/physical_aware/vjs/<N>/b20_{ranks,top,bottom}.csv`
- 판정 (미리 정함): 예 = 모든 영상에 유한 VJS, prompt 마다 상위·하위 목록 (구축)
- 실험 결과: 아직 없음 (GPU 대기). online 추정 GPU ≈ 0.35 h, peak ≈ 11 GB
</details>

<details><summary><b>B21: VJS 와 PC·WMReward 상관</b> (검증 실험) ○ code·리뷰 (4 round) 끝, GPU 대기</summary>

- 보이고자 하는 바: B20 영상에서 VJS 순위가 VideoPhy PC (B8 평가기)·WMReward reward (공식 scorer, −surprise) 와 같은 쪽인가
- 지표: prompt 안 Spearman ρ 평균 + prompt 안 순열 검정, 상위−하위 PC 차 (MWU), 보조 VideoPhy SA·VideoPhy-2 PC
- 판정 (offline 만): 예 = PC ρ 평균 > 0, 순열 p < 0.05, 상위−하위 PC > 0, MWU p < 0.05. online 은 판정 안 함 (강제)
- code: `utils_local/physical_aware/b21_corr.py`; VideoPhy 는 32 개씩 조각 평가 (끊겨도 이어서)
- 실험 결과: 아직 없음. online 추정 GPU ≈ 0.15 h
</details>

<details><summary><b>B24: WMReward 재현·VJS reward 교체</b> (아이디어 설계) ○ code·리뷰 (4 round) 끝, GPU 대기</summary>

- WMReward 공식 code: 있음 (facebookresearch/WMReward, CC BY-NC 4.0, commit f2af537, 사본 `utils_local/third_party/WMReward`, 출처 `SOURCE_WMReward.md`; 추가 다운로드 없음). 공식 기본 scorer ViT-g (`vitg.pt` 16.5 GB) 대신 이미 있는 ViT-L 사용 (바꾼 점), 생성기 MAGI-1 → Wan2.2-TI2V-5B
- 보이고자 하는 바: 같은 후보 묶음에서 Best-of-N (공식 rejection: argmin surprise) 과 reward 만 정확 VJS 로 바꾼 arm (argmax VJS) 의 VideoPhy SA·PC, 기준 = 후보 0
- 설정: online 앞 2 prompt × slot 2 × 후보 4, 256×448×17 / offline vp10 × slot 4 × 후보 4, 480×832×97
- 표: arm 마다 PC·SA (공식 집계 = 점수 ≥ 0.5 비율), arm − base 짝 차, 원점수 평균, 고른 후보의 surprise·VJS
- code: `utils_local/physical_aware/b24_bon.py` (+ `wmreward_bon.py plan·score`)
- 실험 결과: 아직 없음. online 추정 GPU ≈ 0.55 h
</details>

<details><summary><b>B26: VJS 저VRAM 근사</b> (아이디어 설계) ○ code·리뷰 (4 round) 끝, GPU 대기</summary>

- 보이고자 하는 바: 정확 VJS 계산 (J 전체 → σ) 은 두고 정밀도 (bf16)·입력 해상도 (r×r, RoPE 격자 맞춤)·jac chunk 만 바꾼 arm 이 B7 IntPhys 2 짝에서 정확과 같은 짝 판정을 내리며 VRAM·시간을 줄이는가 (SLQ·Hutchinson·rSVD 안 씀)
- arm: lv_bf16_r256_c8 · lv_fp32_r192_c8 · lv_fp32_r128_c8 · lv_bf16_r128_c8 (정확 = fp32 256, online B7 55.9 s/영상, peak 5.2 GB)
- 판정 (arm 마다): 예 = 짝 방향 일치 ≥ 0.8, peak VRAM (torch.cuda.max_memory_allocated) ≤ 0.5×정확, 시간 ≤ 0.5×정확 (같은 batch·GPU). record/<arm>/timing.csv 에 VRAM·시간
- code: `utils_local/physical_aware/b26_lowvram.py`; 결과 `workdir/_analysis/physical_aware/B26/`
- 실험 결과: 아직 없음. online 추정 GPU ≈ 1 h, peak ≤ 5.2 GB
</details>

<details><summary><b>B28: GRPO 용 VJS triplet DB</b> (실험 구축) ○ code·리뷰 (4 round) 끝, GPU 대기</summary>

- 보이고자 하는 바: B20 영상의 같은 prompt 안 (prompt, chosen, rejected) — chosen = VJS 큰 쪽, |ΔVJS| ≤ 0.5·σ_prompt 짝 버림, u_mag 상대 차 ≤ 0.2 짝만
- 단계 (전체 → margin → margin+u_mag) 마다 B21 VideoPhy PC 라벨 일치율·prompt 안 순열 p (+ 이항 p 참고)
- code: `utils_local/physical_aware/b28_triplets.py`; DB `_data/physical_aware/vjs_triplets/<setting>_m<m>_u<u>/triplets.jsonl`
- GRPO 학습은 만들지 않음
- 실험 결과: 아직 없음. online 추정 GPU ≈ 0.03 h
</details>

<details><summary>Codex 리뷰 (gpt-6-astra xhigh, read-only) — 원문 research_log/physical_aware/review/code_review_<묶음>_r<n>_261119.md</summary>

| 묶음 | r1 C/M | r2 C/M | r3 C/M | r4 C/M | r4 뒤 고침 (재리뷰 없음) | 남은 MAJOR |
|---|---|---|---|---|---|---|
| B20·B21 | 0 / 5 | 0 / 4 | 0 / 5 | 0 / 3 | 2 (지문·VJS 완전성 확인, 상위·하위 순열의 관측값 규칙) | 1: VideoPhy 공식 script 의 여러 줄 caption CSV 가 끊긴 경우 (videophy_eval) |
| B24 | 0 / 6 | 0 / 3 | 0 / 2 | 0 / 1 | MINOR 1 (DRY_RUN 지문 캐시) | 1: WMReward 점수 재사용 확인이 앞뒤 1 MiB 지문 (wmreward_bon, 기존 code) |
| B26 | 0 / 8 | 0 / 8 | 0 / 3 | 0 / 2 | MINOR 1 (CPU 거부) | 2: B7 정확에 source.json (checkpoint 내용 지문) 이 없어 경로로만 확인 · 이어 할 때 batch 구성이 바뀔 수 있음 |
| B28 | 0 / 6 | 0 / 4 | 0 / 1 | 0 / 2 | MINOR 1 (SIGKILL 137 = 중단) | 2: PC 를 영상 이름으로만 연결 · u_mag 재사용 확인이 앞뒤 1 MiB 지문 (b5_metrics, 기존 code) |

- **offline 전에 고칠 것 (사용자 결정 11-20 00:56 KST: "지금 실행, MAJOR 6 은 offline 전")**: 위 표의 남은 MAJOR 6. online 작은 실행은 이대로 진행.
- 최대 4 round 규칙으로 멈춤. 남은 MAJOR 6 은 모두 "같은 이름의 영상·가중치가 중간 내용만 바뀐 뒤 이어 하기" 류 (지금 순서대로 처음 돌리면 생기지 않음). GPU 전에 고칠지 결정 필요.
- 기존 code 에 고친 곳 (동작 같음, 쓰기만 tmp → rename·끊긴 줄 정리): `shells/others/physical_aware/_todo.sh` finish, `utils_local/physbench/videophy_eval.py` 집계·끊긴 마지막 줄, `utils_local/physical_aware/b5_metrics.py` condition.json. 이미 돌린 결과에는 영향 없음.
</details>
