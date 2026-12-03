# utils_local/third_party/PhyGenBench — 출처

- repo: https://github.com/OpenGVLab/PhyGenBench (Towards World Simulator: Crafting Physical Commonsense-Based Benchmark for Video Generation, ICML 2025)
- commit: f8642cb796f3bcb01f0b7c1b2ec53b75d357c739 (2024-10-25), `git clone --depth 1` 로 2026-11-18 에 받음. 파일은 고치지 않음 (패치는 작업공간 복사본에만, `utils_local/physbench/phygenbench_eval.py` 의 PATCH 표).
- license: repo 에 LICENSE 파일 없음, GitHub API 의 license = null. 평가에만 쓰고 재배포하지 않음.
- `PhyGenBench_mirror_6afd52f/` = 처음 잘못 받은 다른 저장소 (github PhyGenBench/PhyGenBench @ 6afd52f, 2024-10-17). 쓰지 않음. 질문·prompt data 는 위 판과 같음.
- 가중치: `ckpt/original_ckpt/evaluator/phygenbench/hf_hub/` (HF cache 구조, HF_HUB_OFFLINE=1).
- 2026-11-20 정리: 이 사본 (`utils_local/third_party/PhyGenBench_mirror_6afd52f/`, remote https://github.com/PhyGenBench/PhyGenBench, HEAD 6afd52f9060bb232cfab1668459010f13bb3de0d, 195 파일 7,537,293 B) 은 쓰지 않아 지움 (사용자 11-20). 필요하면 같은 URL·commit 으로 다시 받음.
