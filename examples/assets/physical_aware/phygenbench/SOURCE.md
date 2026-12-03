# PhyGenBench prompt 묶음

- 원본: `utils_local/third_party/PhyGenBench/PhyGenBench/prompts.json` (OpenGVLab/PhyGenBench @ f8642cb), 160 개.
- `full.csv` (160, offline), `online10.csv` (10, online): `python -m utils_local.physbench.make_prompt_sets` 가 만듦. `idx` = prompts.json 번호.
- domain: Force→Mechanics 40, Light→Optics 50, Heat→Thermal 30, Physical·Chemical Properties→Material 40. online 묶음은 domain 크기에 비례 (3·3·2·2).
