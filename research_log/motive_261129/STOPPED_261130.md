# MOTIVE vs VoE a6000_12h 본 실행 — 멈춤 기록 (2026-11-29 23:44 UTC = 11-30 08:44 KST)

이유: 사용자 23:43 UTC "이 서버 주인이 종료해달라고 해서 gpu2,3 process를 종료하자".
방법: chain (`workdir/online/_launch/motive_a6000_chain_261129.sh`, pgid 1508472) process group 에 SIGTERM → 30 초 안에 모두 끝남 (SIGKILL 불필요).
확인: `nvidia-smi -i 2,3` 둘 다 1 MiB, 우리 process 0. GPU3 에는 그때 다른 process 도 없었음. watcher·background loop 없음.

## 멈춘 지점

data key: `workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/motive/_data/cfg=a6000_12h/data=openvid-b7d3176c/pool=1000/q=10x5-9a44ade3/res=352x640x81/fps=16/record/`

| 단계 | 상태 |
|---|---|
| lists (pool 1000, query 10×5) | 끝 |
| latents + valid (1050) | 끝 (빠진 clip 0, pool_valid 1000) |
| flow pair (1050) | 끝 |
| VoE extract v2 (pool 1000) | 끝 |
| grads mask=pair (motion) | pool 1000/1000, query 50/50 끝 (merge npz 는 아직 — select 단계 앞 merge 에서 만듦) |
| grads mask=none (w/o MM) | pool 66/1000 (clip 마다 .npy·.json, 끊긴 clip 은 다시 계산) |
| select · db · ft · gen · eval · dd · table | 시작 전 |

남은 GPU 시간 (A6000 1 장, 추정): grads none 934+50 clip ≈ 2.3 h → FT 6 arm ≈ 1.7 h → 생성 350 ∥ eval ≈ 6 h → 표. 합 ≈ 10 h.

## 재개 명령 (같은 명령 = 이어 하기; 끝난 clip 은 건너뜀)

```bash
cd <ROOT>
E="CONFIG=a6000_12h OPENVID_ROOT=datasets/openvid/motive_root GPU=2 SHARE_GPU_LOCK=1"; R=shells/online/exp_main/data_curation/run_all.sh
env $E STAGES="grads select db" bash $R
env $E STAGES=ft bash $R
env $E EVAL_FOLLOW=1 STAGES="eval dd" bash $R &   # gen 과 겹쳐 돌림
env $E STAGES=gen bash $R; wait
env $E STAGES=table bash $R
```
(DETACH=1 을 앞에 붙이면 각 단계가 detach. 다른 서버로 옮기면 workdir 의 위 data key 폴더와 `datasets/openvid/motive_root` 를 같이 옮겨야 함 — 영상 sha 로 지문을 대조하므로 경로가 달라도 내용이 같으면 이어짐.)
