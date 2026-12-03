# AllTracker (ICCV 2025) 공식 code — MOTIVE motion mask 의 flow 모델
- 출처: https://github.com/aharley/alltracker (MIT)
- commit: e7553135e7b361590dbccd10e2b274b024f41cd6 (2026-05-07)
- 받은 날: 2026-11-29 (사용자 승인, MOTIVE 재구현). 원본은 고치지 않는다 (.git 은 지움).
- 가중치: ckpt/original_ckpt/flow/alltracker/alltracker.pth (HF aharley/alltracker @ c8ba3122, sha256 ffd9ebcf…, SOURCE.json)
- 쓰는 곳: utils_local/motive/flow.py (nets.alltracker.Net(16).forward_sliding)
