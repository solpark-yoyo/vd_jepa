# VideoPhy-2 prompt 묶음

- `source/videophy2_test.csv`: HF datasets videophysics/videophy2_test @ 90b81ffa54f565d9e40e83b7a2c247ba1dccfa2b (MIT), 2026-11-18 에 받음. 행 = 모델별 사람 평가 3397 개.
- 공식 test prompt 590 개와 순서: `utils_local/third_party/VideoREPA/evaluation/VIDEOPHY2/videophy2.csv`.
- `full.csv` (590, offline), `online10.csv` (10, online): `python -m utils_local.physbench.make_prompt_sets` 가 만듦. 생성에는 `caption` (짧은 원문) 을 씀.
- 트랙: track = caption 의 행에서 가장 많은 category (Activity 428, Interaction 162). Hard = `is_hard_any` (한 행이라도 is_hard=1, 180 개). 행마다 is_hard 가 다른 caption 이 11 개 있어 규칙이 필요함; 다수결 판 (179 개) 은 `is_hard_majority` 로 함께 둠.
- online 묶음: track × hard 층 크기에 비례해 나누고 층 안에서 고르게 뽑음.
