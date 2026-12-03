# VBench 공식 code — MOTIVE eval 의 Dynamic Degree
- 출처: https://github.com/Vchitect/VBench (Apache-2.0), commit fd18b3d055cb0fc6f066ca90fe2c3c8cbb698490 (--depth 1, .git 지움)
- 받은 날: 2026-11-29 (사용자 승인). 원본은 고치지 않는다.
- 가중치: ckpt/original_ckpt/evaluator/vbench/raft/models/raft-things.pth (VBench utils.py 의 dropbox models.zip, sha256 fcfa4125…, SOURCE.json)
- 쓰는 곳: utils_local/motive/dynamic_degree.py (vbench.dynamic_degree.DynamicDegree 그대로)
- 2026-11-30: 6 차원 (MOTIVE Table 1) 채점 utils_local/motive/vbench_eval.py (custom_input, 공식 안쪽 함수 그대로) + vbench_table.py. 가중치 ckpt/original_ckpt/evaluator/vbench/{dino,clip,aesthetic,pyiqa,amt,raft}/ (각 SOURCE.json), env vbench (research_log/motive_261129/VBENCH_ENV.md).
