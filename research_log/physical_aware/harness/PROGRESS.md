# run_261105_jepa — PROGRESS (오프라인 진행 상황)

갱신 11-14 18:33 KST (`python3 ps/progress.py runs/run_261105_jepa`; TODO shell 이 시작·끝날 때도 자동 갱신). 노션 대신 이 파일을 본다. 바깥망에 결과가 돌아오면 같은 내용을 노션 Monitoring 에 반영.

## idea_01 — Physical-Aware: JEPA Score 를 physical plausibility reward 로

stage `prepared` · image `aris-ps-run_20261114_jepa:h100`

| milestone | TODO | 상태 | 판정·요약 | 마지막 로그 |
|---|---|---|---|---|
| M0 | B1 `실험 구축` 물리 타당·위반 video 집합 + JEPA-SCORE pipeline | · 아직 |  | 0분 전: [B1] DRY_RUN: 결과 안 씀 |
| M1 | B2 `검증 실험` JEPA Score ↔ physical plausibility | · 아직 |  | 0분 전: [B2] DRY_RUN: 결과 안 씀 |
| M2 | B3 `아이디어 설계` JEPA quantity 를 LoRA reward 로 | · 아직 |  | 0분 전: [B3] DRY_RUN: 결과 안 씀 |
| M3 | B4 `아이디어 설계` contrastive reward | · 아직 |  | 0분 전: [B4] DRY_RUN: 결과 안 씀 |

<details><summary>GPU (nvidia-smi)</summary>

```
0, NVIDIA GeForce RTX 4090, 7 %, 8853 MiB, 24564 MiB
```

</details>

## Details

- 상태: ✓ 끝 (판정) · ▶ 실행 중 (runs.pid 의 process 가 살아 있거나, 로그가 15 분 안에 갱신되고 결과보다 새로움) · ■ 중단·미완 · · 아직.
- 판정 원본은 `ideas/idea_*/results/<TODO>.json`, 결과 블록은 `LOOP_RESULTS.md`, 로그는 `logs/<TODO>.log`.
