# Experiment Tracker

- M0 의 R000–R005 는 온라인 기능 확인 (`shells/jepa_score/online/run_check.sh`) 과 오프라인 `bash RUN.sh M0` 가 같은 순서로 돈다. 값이 다른 곳은 "online / offline" 으로 적었다.
- "준비 (online)" 은 오프라인으로 넘기기 전에 온라인에서 끝내는 일이다. 오프라인 loop 이 실행하는 것이 아니다.
- N_MAIN, N_SUB 의 계획 값은 1,000 과 200 이다. GPU 시간 상한에 맞춰 줄면 `results/budget.json` 의 값이 쓰인다.

| Run ID | Milestone | Purpose | System / Variant | Split | Metrics | Priority | Status | Notes |
|--------|-----------|---------|------------------|-------|---------|----------|--------|-------|
| R000 | M0 | sanity: code 시험 | pytest `utils_local/jepa_score/tests` (CPU) | 합성 clip | 실패 0 (env vd: 28 passed, 실행 image: 26 passed + 2 skipped) | MUST | TODO | 2026-11-14 온라인 서버에서 통과 (env vd 28 passed, image t35-v41 26 passed + 2 skipped; idea 폴더의 smoke 도 같은 결과). target (python 3.10 + torch 2.9.0) 은 서버 밖 CPU 에서 26 passed + 2 skipped. 오프라인 M0 가 다시 돌린다. skip 2 개는 transformers ≥ 4.53 이 있어야 하는 공식 class 대조 |
| R001 | M0 | sanity: T 별 비용 | online: T = 2, 4, 8, 16 (JAC_CHUNK 8) + T = 8 (JAC_CHUNK 16) / offline: T = 8, 16 (JAC_CHUNK 8) + T = 16 (JAC_CHUNK 32) | online: pilot clip 앞 2 개 / offline: 표본 앞 2 개 | clip 당 total_s, peak_vram_mib, chunk 사이 max \|Δscore\| | MUST | TODO | T = 16 이 실패해도 기록하고 다음 단계로 간다. 온라인 4090 확인은 2026-11-14 현재 GPU 대기 중 |
| R002 | M0 | sanity: 분포와 resume | online: T = 8 / offline: T = 16 (center) | online: pilot clip 중 25 분에 들어가는 만큼 / offline: 표본 중 10 분에 들어가는 만큼 | score min / median / max, eps 아래 singular value 개수, 측정 성공률 | MUST | TODO | clip 수는 R001 의 timing 으로 정한다 |
| R003 | M0 | sanity: batch | BATCH = 2 대 1 (online: T = 4 / offline: T = 8) | 앞 2 개 | max \|Δscore\| | MUST | TODO | |
| R004 | M0 | sanity: 변형 경로 | reverse, shuffle, freeze, hflip (online: T = 4 / offline: T = 8) | 앞 2 개 | 변형별 Δscore (참고용, 판정 아님) | MUST | TODO | 2 clip 이므로 C2 의 근거로 쓰지 않는다 |
| R005 | M0 | sanity: 산출물 | major / minor sheet, timing_all.csv, monitor 표 | R001–R004 의 결과 | 파일 생성, flag 없음 | MUST | TODO | |
| R006 | M0 | offline 만: 온라인과 같은 계산인지 | `vjepa2_torch --ref configs/ref_made.npz`, `--ref configs/ref_clip0.npz` 를 CPU 와 GPU 로 | 만든 clip, 표본 첫 clip | frame 과 model 입력 일치, embedding max \|Δ\| (CPU ≤ 1e-3, GPU ≤ 1e-2) | MUST | TODO | 기준값은 온라인 (env vd, CPU) 에서 만든다: `configs/ref_made.npz` 는 2026-11-14 에 넣었고, `configs/ref_clip0.npz` 도 2026-11-14 에 넣었다 (첫 표본 clip). `RUN.sh M0` 가 맨 먼저 실행한다. 기준값이 없으면 건너뛰고 not measured 로 남는다 |
| R007 | M0 | offline 만: 표본 census | `videos.py` (decode 만, GPU 안 씀) | 표본 목록 전체 | 읽히는 clip ≥ 99 %, 짧은 clip 수, 8 bit 초과 clip 수 | MUST | TODO | |
| R101 | 준비 (online) | 표본 목록 | `00_sample.sh` N = 1,000, SEED = 0 | OpenVid-1M.csv | eligible 수, 목록 1,000 행 | MUST | DONE | 2026-11-14: 1,019,957 행 중 eligible 556,941, 1,000 행 (`OPENVID_CSV=datasets/openvid/OpenVid-1M.csv`). 1,000 개 모두 zip index 에 있다 (10.1 GB, 157 zip) |
| R102 | 준비 (online) | clip 받기 | `00b_fetch.sh`: HF zip HTTP range (기존 `utils_local/proxy/openvid_zip.py` 의 range 읽기와 CRC32 확인을 그대로 쓴다. proxy 의 video 규칙으로 거르거나 다른 clip 으로 바꾸지 않는다) | 표본 1,000 clip | 받은 수, sha256 기록 | MUST | DONE | 2026-11-14 (사용자 승인): 1,000 / 1,000, 10.09 GB, 13 분 36 초, 실패 0, sha256 은 `research_log/jepa_openvid/fetch/fetch_log.csv`. 온라인 census: 없음 0, 읽히지 않음 0, 짧음 0, 8 bit 초과 0 |
| R103 | 준비 (online) | 오프라인 반입 | code + clip + checkpoint 묶음 | 오프라인 서버 | 파일 수와 sha256 일치 | MUST | TODO | |
| R104 | M1 | B1, B3 측정 | T = 16, center, none | 표본 N_MAIN clip | score, timing.csv, pixel 통계 | MUST | TODO | 목록 순서로 재므로 앞 N_SUB 개가 먼저 끝난다. M2 나 M3 가 먼저 돌면 그 앞 N_SUB 개는 거기서 잰다 |
| R105 | M1 | B1, B3 분석 | 분포, major / minor sheet, nuisance 회귀, eps 바닥 | R104 | Table 1, 3, Fig. 1, 2 | MUST | TODO | `02_topk.sh`, `04_analyze.sh` (nuisance, floor) |
| R201 | M2 | B4 측정 | reverse, T = 16 | 표본 앞 N_SUB clip | score | MUST | TODO | |
| R202 | M2 | B4 측정 | shuffle, T = 16 | 표본 앞 N_SUB clip | score | MUST | TODO | |
| R203 | M2 | B4 측정 | freeze, T = 16 | 표본 앞 N_SUB clip | score | MUST | TODO | |
| R204 | M2 | B4 대조 | hflip, T = 16 | 표본 앞 N_SUB clip | score | MUST | TODO | noise floor |
| R205 | M2 | B4 분석 | paired Δ, bootstrap CI, Wilcoxon + Holm | R104, R201–R204 | Table 4, Fig. 3 | MUST | TODO | |
| R301 | M3 | B2 측정 | window = start, T = 16 | 표본 앞 N_SUB clip | score | MUST | TODO | |
| R302 | M3 | B2 측정 | T = 8, center | 표본 앞 N_SUB clip | score | MUST | TODO | |
| R303 | M3 | B2 분석 | Spearman ρ, Kendall τ, 상하위 10 % 겹침 | R104, R301, R302 | Table 2 | MUST | TODO | |
| R401 | M4 | B5: surprise 비교 | V-JEPA 2 predictor surprise | 표본 앞 N_SUB clip × 변형 | paired accuracy | NICE | TODO | M4 는 구현 전이다 (`RUN.sh` 에 없다). R402–R405 도 같다 |
| R402 | M4 | B5: 싼 대체량 | top-k singular value, embedding kNN density, norm | R104 의 sv, emb 파일 | JEPA-SCORE 와의 ρ | NICE | TODO | GPU 불필요 |
| R403 | M4 | B5: Gaussian 점검 | embedding 주변 분포와 공분산 | R104 의 emb 파일 | 정규성 통계 | NICE | TODO | GPU 불필요 |
| R404 | M4 | B5: 외부 label | IntPhys 2 possible / impossible | IntPhys 2 | pair accuracy | NICE | TODO | 다운로드와 license 확인 필요 |
| R405 | M4 | B5: real 대 generated | 기존 Wan2.2 pilot clip | pilot 의 real, generated clip | AUC | NICE | TODO | |
