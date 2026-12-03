# 남은 문제 (2026-11-27 17:45 KST, 사용자 지시로 multi-GPU·GPU 작업 멈춤; 아직 손대지 않음)

1. **gen batch 1 대 batch 2 가 다름** (`jepa_reward/gen.py`, Wan2.2, 256×448×17, nfe 20, prompt 2 × seed 2)
   - GPU 한 장 batch 1 대 GPU 2 장 batch 2 (`shells/others/check/batch_n_matches_batch1.sh`): latent max|차|/max|A| 0.73–0.86, rel L2 0.36–0.58, cos 0.83–0.93.
     시작 noise 는 같음 (항목마다 `torch.Generator("cpu").manual_seed(seed)`), sampling 도중에 갈라짐.
   - GPU3 한 장에서 --num_gpus 1 대 2 (둘 다 batch 1, worker 2 개 = MG_TEST_DEVICES=3,3): latent max rel 0.0, mp4 4 개 byte 까지 같음 → GPU 로 나누기는 문제가 아님, batch 크기가 원인.
   - 의심 (조사 안 함): batch 안 prompt padding / attention mask, CFG cond·uncond 를 붙이는 방식, negative prompt 브로드캐스트, scheduler 의 step noise, bf16 batched kernel.
   - 다음에 볼 것: 같은 prompt·seed 를 batch 2 의 두 칸에 (두 출력이 서로 다르면 batch 경로 안, 같고 batch 1 과만 다르면 batch 모양 수치·padding·CFG), denoise 한 step 의 텐서를 batch 1 과 2 로 비교.
   - 대안: gen 은 GPU 당 batch 1 (+ --num_gpus N 으로 항목만 나눔), batch 는 measure·평가 단계에만.
   - 자료: `workdir/_analysis/physical_aware/batch_n_matches_batch1/{record,results,eval}/p2s2_256x448x17_nfe20/` (b1, bN_g2_gen2_vjs2_b52_vp2, gpu3_n/n1·n2).
2. **VideoPhy PC 가 batch 구성에 따라 다름** (Full-VJS-vs-PC thread 의 시험): 최대 0.031 (VJS·WMReward 는 같음).
   자료 `workdir/_analysis/physical_aware/_test_topk_vjs_db100_n{1,2}_261127/eval/gen/proxy_pc_videos.csv`.
0. (멈출 때 끝나지 않은 GPU 시험; 아래 우선순위 밖) GPU 시험: VJS·b5·VideoPhy 의 N=1 대 N=2, 끊고 다른 N 으로 이어 하기 (GPU 에서). CPU 시험은 통과함 (`utils_local/check/tests/common/test_num_gpus.py`).

## 추가 (08:48Z, 기록만 — 멈춤 유지, code 는 고치지 않음)
3. `physbench/videophy_eval.py`: 공식 출력 `record/videophy_pc.csv` (·sa) 와 그 지문을 평가 실행 하나에 묶기 (run ID 또는 hash) — 지금은 csv 가 여러 실행의 append 이고 지문은 ckpt·영상·공식 code 만.
4. `jepa_score/measure.py`: score 줄마다 원본 영상 sha 를 적기; id 의 "마지막 줄" 을 mtime 대신 줄의 순번·실행 ID 로 고르기 (지금 `last_lines` 는 파일 mtime 순).
5. `_todo.sh`·`_stage.sh`: finish 의 GPU-h 가 CPU 단계도 GPU 시간으로 셈 (`gpu_count` × 전체 시간); 공용 cache 기본값이 `~/.cache` (offline 서버용으로 ROOT 기준·env 로).

## 우선순위
1 → 2 → 3 → 4 → 5 (gen batch 차이, VideoPhy PC batch 차이 0.031, 그다음 3–5).

## 진행 (2026-11-27 19:30 KST~, GPU2·3 허가)
1. gen batch 차이 → 원인 확인 (`workdir/_analysis/physical_aware/gen_batch_probe_261127/probe_{auto,math}.json`):
   같은 run 두 번 0, batch 2 의 두 칸 0 (batch 경로 버그 아님); text encoder embedding batch 1 대 2 rel 2.9% (uncond 2.3%), transformer 한 step cond·uncond 0.75%,
   CFG 결합 3.1%; step 별 P0 latent 차이 0.07% → 36% (math SDPA 도 31%). = bf16 batch 모양 수치 차이의 증폭. 고치는 대신:
   gen 은 비교할 영상을 같은 --batch_size 로 (기본 1), GPU N 장은 batch 를 통째로 나눠 (shard_items block = batch_size) N 과 무관.
2. VideoPhy PC 0.031 → 공식 mPLUG-Owl 추론이 batch 안 오른쪽 padding·bf16 (공식 code, 고치지 않음). batch 구성이 같으면 같은 점수 →
   videophy_eval 도 batch 를 통째로 worker 에 나눔 (N 과 무관). 다른 batch 크기·구성끼리의 점수 비교는 ≤ 0.03 차이가 있을 수 있음 (문서).
3–5. 고친 diff (Codex 2 round, overlay CPU 시험 통과) = `research_log/batch_infer_261127/pending_oi345/*.diff` — **아직 적용 안 함**: 고치는 파일 (measure.py·videophy_eval.py·
   merge_scores.py·_stage.sh·_todo.sh) 을 GPU2 의 leading sgv n100 + topk_vjs pipeline 이 뒤 단계에서 다시 씀. 그 pipeline 이 끝나면
   `cd ori_vd_jepa_0 && for d in research_log/batch_infer_261127/pending_oi345/*.diff; do patch -p1 < "$d"; done` 로 적용.
