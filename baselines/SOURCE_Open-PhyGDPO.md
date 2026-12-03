# utils_local/third_party/Open-PhyGDPO — 출처

- repo: https://github.com/caiyuanhao1998/Open-PhyGDPO (PhyGDPO, ECCV 2026, arXiv 2512.24551)
- commit: e51ad86203e27d6b4a2d392e17c280fdaa491d5e (2026-11-07), `git clone --depth 1` 로 2026-11-18 에 받음. 파일은 고치지 않음.
- license: repo 최상위 LICENSE 없음 (GitHub API license = null). 안의 DiffSynth-Studio = Apache-2.0, PhyAugPipe/videophy = MIT.
- 쓰는 곳: 평가 protocol 참고만 (사용자 결정 2026-11-18: baseline 으로 쓰지 않고 ckpt 도 받지 않음; 공개 ckpt 는 재구현판).

- 2026-11-20 정리: upstream 이 git 에 넣어 둔 symlink 4 개를 지움 (가리키는 곳이 저자 cluster 라 이 서버에서 깨져 있고, 우리 code·shell 은 Open-PhyGDPO 를 부르지 않음; 되돌리기 `git -C utils_local/third_party/Open-PhyGDPO checkout -- <경로>`):
  - `PhyAugPipe/collect_train_data` → `/data/home/yuanhaoc/DiffSynth_Studio_v1/collect_train_data/`
  - `PhyAugPipe/T2V_data` → `/fsx-project/yuanhaoc/T2V_data/`
  - `DiffSynth-Studio/results` → `/fsx-project/yuanhaoc/eval_results_all`
  - `DiffSynth-Studio/models/train` → `/fsx-project/yuanhaoc/trained_models/train/`
- 2026-11-20 정리: 사본 전체 (`utils_local/third_party/Open-PhyGDPO/`, HEAD e51ad86203e27d6b4a2d392e17c280fdaa491d5e, 608 파일 227,259,324 B) 를 지움 (우리 code·shell 참조 0, 사용자 11-20 "안 쓰는 repo 2 개만 지움"). 이 SOURCE 파일만 남김; 필요하면 위 URL·commit 으로 다시 받음.
