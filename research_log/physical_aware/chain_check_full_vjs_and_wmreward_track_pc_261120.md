# 방법 사슬 대 code — full VJS 와 WMReward 가 VideoPhy PC 를 대표하는가 (GT [보조 실험] 기존 metric 과의 상관, 2026-11-20)

진입: `shells/<online|offline>/exp_add/vjs_phy/full_vjs_and_wmreward_track_pc.sh` (단계 `_gen_rank_stage.sh` → `_rank_corr_stage.sh`, 몸통 `others/physical_aware/{gen_rank_body,gen_rank_corr_body}.sh`). scorer ViT-L (논문 ViT-g; 사용자 11-20 "일단은 ViT-L").

| GT 사슬 | code | 맞음 |
|---|---|---|
| seed 100 개 VD inference | `_gen_rank_stage.sh` → `jepa_reward.gen` (offline vp10 × seed 0–99, 480×832×97, NFE 50; online 2 × 8, 작은 시험) | ✓ (offline) |
| 영상마다 full VJS | `jepa_score.measure` (정확 VJS, offline T16 s6 / online T8 s2) → `b20_rank` 순위 | ✓ |
| 영상마다 WMReward | `wmreward_bon score` (공식 scorer, V-JEPA 2 surprise, reward = −surprise; ViT-L) | ✓ (scorer 크기만 다름) |
| 영상마다 VideoPhy PC (reference physical coherence) | `physbench.videophy_eval --bench videophy` (공식 VideoCon-Physics) | ✓ |
| 짝 DB (video – full VJS, WMReward, PC) | `b21_videos.csv` (영상별 한 줄: vjs, wmreward, videophy_pc·sa, videophy2_pc) | ✓ |
| proxy 기준 상위 thre · 하위 thre (thre = 0.1) | full VJS: `b20_rank` 의 B20_TOPK (offline 10 of 100 = 0.1). WMReward: **새** `b21_corr proxy` 가 같은 k 로 prompt 안 상위·하위를 다시 고름 | ✓ (online 은 2 of 8 = 0.25, 판정 안 함) |
| proxy 별 PC 와의 corr | `b21_corr proxy` → `eval/physical_aware/proxy_pc/<N>/proxy_pc.{csv,json}`: 행 = proxy {full_vjs, wmreward}, 열 = 상위 PC · 하위 PC · 차 · seed 묶음 순열 p · MWU p · prompt 안 ρ 평균 · 순열 p | ✓ (새로) |

- 바뀐 code: `utils_local/physical_aware/b21_corr.py` (`proxy` subcommand, `proxy_ranks`), `shells/others/physical_aware/gen_rank_corr_body.sh` (proxy stage + 판정 파일 목록), 진입 shell 두 벌, 단계 shell 두 쌍 이름·자리 (`vjs/ours/vjs_ranks_gen_videos.sh` → `exp_add/vjs_phy/_gen_rank_stage.sh`, `vjs_rank_agrees_pc_wmreward.sh` → `_rank_corr_stage.sh`; 결과 key 는 옛 값 그대로 = resume).
- 시험: `utils_local/check/tests/physical_aware/test_proxy_pc.py` (proxy 표 부호·ρ, 다시 돌림·설정 다름, 값 빠짐) 3 개 통과, DRY_RUN online·offline exit 0.
- resume·batch: 생성·VJS·VideoPhy·WMReward 는 각 단계의 영상 단위 이어 하기 그대로, proxy 표는 CPU 로 매번 다시 계산 (설정 파일 `proxy_conf.json` 이 다르면 덮지 않고 exit 2).
- Codex r1 (gpt-6-astra xhigh): 0 CRITICAL · 2 MAJOR · 1 MINOR, 모두 고침 — ① 평가기 값이 빠지면 보고한 상위−하위 차와 순열 관측값의 선별이 달라짐 → 결측이 있으면 순열 p 를 쓰지 않고 `perm_note` 를 남김 (값이 다 있으면 그대로), ② offline shell 을 그 폴더에서 파일 이름만으로 `DETACH=1` 실행하면 `workdir/online/` 으로 감 → 진입 shell 이 `WD_MODE` 를 자기 mode 로 export, ③ `proxy --n_perm 0` 거부. 시험 5 개 (2 개 추가) 통과, DRY_RUN online 47 줄 모두 `workdir/online/`, offline 41 줄 모두 `workdir/offline/` (폴더 안에서 실행해도 같음).
- Codex r2 (사용자 지시 11-20: gpt-6.1-terra · ultra): 0 CRITICAL · 2 MAJOR · 1 MINOR. 고침 — ① 표의 PC 는 VideoCon-Physics 원점수 (0–1) 평균·상관임을 `metric_note` 에 밝히고, 논문식 PC 집계 (원점수 ≥ 0.5 비율) `top_pc_rate`·`bottom_pc_rate` 열을 더함, ② `--require_all 0` 일 때 두 proxy 를 PC·WMReward 가 모두 있는 같은 영상 집단에서 비교하고 `n_missing` 을 원래 목록 기준으로 기록. 안 고침 — MINOR `_runtime_env.sh` 의 `${HOME}/.cache`·`${HOME}/tmp`: 모든 shell 공통 초기화이고 4090 공용 lock·cache 라 이 단위에서 바꾸지 않음. 시험 6 개 통과 (physical_aware 319), DRY_RUN online·offline exit 0.
- Codex r3 (gpt-6.1-terra · ultra): 0 CRITICAL · 1 MAJOR · 2 MINOR. 고침 — MAJOR: `--require_all 0` 에서 원래 상위 영상이 빠지면 k 가 줄던 것 → 원래 목록의 prompt 별 k 를 그대로 쓰고, 남은 영상이 2k 보다 적은 prompt 는 상위·하위를 고르지 않고 `prompts_too_few_for_k` 로 남김. MINOR: VideoPhy-2 는 공식 inference 가 영상 하나씩이라 batch 가 1 임을 몸통에 적음. 안 고침: `_runtime_env.sh`·`_cfg.sh` 의 HOME cache·공용 lock (위와 같은 이유).
- Codex r4 (gpt-6.1-terra · ultra): 0 CRITICAL · **0 MAJOR** · 2 MINOR. 고침 — `b20_ranks.csv` 의 vjs 가 유한하지 않으면 멈춤. 안 고침 — HOME cache (위와 같음). 시험 physical_aware 320 개 통과, DRY_RUN online·offline exit 0.
