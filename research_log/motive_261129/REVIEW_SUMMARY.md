# MOTIVE 재구현 — Codex 리뷰 기록·남은 문제 (2026-11-29)

리뷰: `TOPIC=motive_261129 PROMPT=research_log/motive_261129/review/codex_prompt_motive.md bash shells/others/check/codex_review.sh …`
(기본 모델 gpt-6.1-terra ultra, read-only, 이 서버는 `--skip-git-repo-check` wrapper). Codex 에는 경로·목적·논문 링크만 줌. 원문 `review/r<k>_{compute,select_ft,eval_shells}.md`.

| round | CRITICAL | MAJOR | MINOR | 비고 |
|---|---:|---:|---:|---|
| r1 | 0 | 24 | 3 | stale 산출물, 지문 (경로·크기만), shape 확인, Fastfood S, hp_fp, query 목록, FT 정밀도·불균등 GB, table 집합·sentinel, DKEY |
| r2 | 1 | 18 | 6 | CRITICAL = track0 변위가 frame 0 좌표 → 기본 FLOW_MODE=pair (frame f 좌표 backward flow) |
| r3 | 1* | 18 | 9 | *body 의 `latents valid` 인자 — Codex 가 고치기 전 판을 읽음 (이미 고쳐져 있었음). 실제 CRITICAL 0 |
| r4 | 0 | 18 | 4 | 경로 제한, 전체 sha 지문, latent·mask 출처 대조, seed bootstrap, 판정 문구 |
| r5 | 0 | 18 | 6 | 반복 지적 (pair·751·keyword query) + hardening. vp2_retry 옛 점수·table caption 짝 확인만 고침 |

## 결정 (Codex 가 반복 지적했지만 유지, 이유)

- `FLOW_MODE=pair` 기본: 논문 §2.1 은 인접 frame flow, §3.4/Eq.12 는 "AllTracker 출력 D_f" 로 모호. track0 (frame 0 기준 누적 변위) 은 frame 0 좌표라 이동한 물체가 아닌 출발 위치를 가중 (r2 CRITICAL). `--flow_mode track0` 은 논문 글자 그대로의 선택지로 남김.
- `t=751` 기본: 지시서·논문 요약본 값. Codex 는 Appendix F.1 의 "trajectory 중간점" → Wan2.2 UniPC shift 5·50 step 가운데 = timestep 833 (`--t mid`) 을 권함. 선택지로 둠.
- query = OpenVid caption keyword 로 고른 실제 clip (미검수). 논문 query (Veo-3 생성·수동 검수) 는 비공개. 결과에 "미검수 대체 query" 로 명시. `--query_fixed` 로 검수 목록을 줄 수 있음.
- A6000 본 실행 FT = LoRA rank 16, lr 1e-5 (논문 = DiT full FT): 5B full FT (fp32 master+Adam ≈ 80 GB) 는 48 GB 에 안 들어감. 모든 arm 같은 설정.
- 해상도 352×640×81 @16 fps: 256×448 은 base Wan2.2-5B 영상이 깨짐 (색 노이즈; 11-18 과 같은 현상), 480×832×81 은 생성 118 s/영상이라 7 arm × 50 prompt 가 시간 예산을 넘음.

## 남은 문제

- FSDP (full FT, `--mode full` cuda) 경로는 한 번도 실행되지 않음 (CPU 시험 불가) → offline H100 첫 실행을 `--max_steps 2 --save_every 1` 로 먼저.
- `lists.json` 에 `eligible_sha256` 이 아직 없음 → 적격 영상 집합이 바뀌어도 경고만 (지금 실행 보호 때문에 그대로).
- select 의 hp_fp 에 flow_mode·tracker·VAE/T5 지문이 빠짐 (r5) — 같은 실행 안에서는 경로 key (mask=<flow_mode>) 로 분리됨.
- db_compare fingerprint 에 영상 존재 여부 없음, gen_ft 직접 호출 시 gen 출력 경로 제한 없음, vp2_retry·dynamic_degree 하위 경로 symlink 검사 (r5 MAJOR, 본 실행 경로와 무관).
- online FT 는 GPU 수 N 이 바뀌면 bf16 all-reduce 순서 차이 (본 실행 N=1).

## 추가 arm (vjepa_feat·wmreward) 리뷰 (2026-11-30)
- python (wmreward_pool·select): r1 CRITICAL 0 / MAJOR 14, r2 CRITICAL 0 / MAJOR 9 → device 버그·24 fps 96 frame 고정·condition 검증·rule code sha·query id 대응 고침. 공용 wmreward_bon·extract 지적은 다른 thread 소유라 우리 쪽 확인으로 막음.
- shell·table: r1 CRITICAL 0 / MAJOR 9.
- **중요한 남은 한계 (Codex r1 shell)**: VoE·V-JEPA feat·WMReward 점수는 원본의 가운데 4 초 구간, FT latent·MOTIVE gradient·motion 크기는 처음부터 81 frame (16 fps, 5.06 초). 긴 clip 에서는 선택에 쓴 장면과 학습 장면이 다를 수 있음 (OpenVid clip 중앙값 8.8 초). VoE arm 은 11-29 본 실행이 이미 이 조건. 결과 해석 때 표기.
- shell·table r2: CRITICAL 0 / MAJOR 8 / MINOR 2 — 반복 지적 (DKEY root·적격 집합, 선택 4 초 구간 vs 학습 시작 구간, pair·keyword query, N>1 FT) 은 위 "남은 문제"·SHELLS.md 에 기록, select 단계의 grads npz 재대조·voe extract 가 valid 대신 POOL0 을 씀·독립 CLI seed ID 검증·HOME cache 는 이번 실행 (seed 1 개, pool 1000 valid 1000) 결과에 영향 없어 남은 문제로 둠.
- VBench (vbench_eval·vbench_table·vbench_all_arms.sh): r1 CRITICAL 0 / MAJOR 9 / MINOR 3 → 고침 (manifest 만 평가, code_fp, NaN 검사, motion_smoothness 장치 = 공식 torch.device('cuda') 분기 고정, symlink); r2 CRITICAL 0 / MAJOR 7 / MINOR 2 → 고치는 중. env vbench = vd clone + numpy 1.26.4 (VBENCH_ENV.md).
  → r2 고침 (arm 조건 검증, DIMS 경로, AMT NaN, dd count_num, gen 지문 묶음, wrapper 지문, sha cache pytest 전용, 캡션 메타, frame 가중). pytest vbench 24 / motive 129 passed.

## seed 추가·해상도 비교 code 리뷰 (2026-12-02; table --pairs·SEL_SEED·res_compare·run_check)
- r1 CRITICAL 0 / MAJOR 12 / MINOR 2 → 이번 code 의 지적 고침. r2 CRITICAL 0 / MAJOR 8 / MINOR 4 (고친 뒤 판을 읽음).
- r2 에서 고치지 않은 것: (a) 부호 p 는 영상마다 seed 평균 뒤 계산 → seed 변동을 반영하지 않음 (보고할 때 "주어진 seed 들에 대한 p" 라고 적음), (b) res_compare sheets.jsonl symlink·남은 JPG·sheets --out_dir 무시, (c) valid_check.json FRAC 공유, (d) 설계 항목 (eligible 경고, pair, keyword query, 가운데 4 초 대 시작 구간, N>1 FT, HOME cache).
- db_eval r3 CRITICAL 0/MAJOR 5 (고침), r4 CRITICAL 0/MAJOR 3: (1) VP-2 caption 규칙 = 모든 arm 같은 첫 문장 (전체 caption 은 길이 초과라 못 씀; 짧은 것도 첫 문장으로 통일), (2) VP-2 중단 시 영상 단위 저장 없음 (공용 inference), (3) VP_BATCH=4 고정 전제 — 결과 보고에 명시하고 넘어감.
- FT 구간 (ftwin) python r1 CRITICAL 0/MAJOR 4, r2 0/7; shell·table r1 0/9, r2 0/6 (각 2 round, CRITICAL 0). r2 의 남은 MAJOR 는 기존 설계 (가운데 4 초 기본 arm, keyword query, pair, T_FIX, N>1 FT, hp_fp) 와 우리 data 에 없는 경우 (16 fps·하위 폴더). 점수 window 덮는 frame: VoE·V-JEPA 0–108, WMReward 0–119 (24 fps).
- 공식 config (CONFIG=official·SEL_FROM·sel_import·vbench): r1 CRITICAL 0/MAJOR 11 (고침), r2 CRITICAL 0/MAJOR 9/MINOR 1. r2 에서 남긴 것: sel_import 의 영상 지문이 선택 당시가 아니라 12-02 ftwin 기록 (pool 1000 은 11-30 wmreward video_sha 와 일치 확인, query 는 대조 안 함), vbench ARM_DIR_* 로 직접 줄 때 key 확인 (기본 경로엔 해당 없음), 나머지는 기존 설계.
- 공식 config chain (`workdir/online/_launch/motive_official_chain_261203.sh`, 12-03): r1 CRITICAL 0 / MAJOR 11 / MINOR 3 → chain 지적 고침 (자식 DETACH=0, 재시작 때 done 표시 새로, 일꾼 rc 검사, ftwin log 의 마지막 시작 뒤 [Done] 만 인정, base 영상 50·captions 확인, CHAIN_LOG 경로 제한). r2 CRITICAL 0 / MAJOR 8 / MINOR 1 → dry-run 은 scratch state 만 쓰게 고침. 나머지는 기존 설계 항목 (가운데 4 초 기본 arm, t=751, pair, N>1 FT, eligible_sha256, LoRA·rep 5, keyword query). 12-03 00:11 UTC 시작 (WAIT_PID=3221966).
