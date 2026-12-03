- **MAJOR** — `shells/others/physical_aware/B28.sh:18`: B20 조건 문자열만 확인하고 실제 영상 지문은 대조하지 않아, 영상 교체 후 새 DB를 만들면 과거 VJS·PC와 새 `u_mag`이 섞입니다. **수정:** 계산 전에 현재 영상을 B20·B21의 저장된 지문과 대조하고 불일치 시 중단하세요.
- **MINOR** — `utils_local/physical_aware/b5_metrics.py:239`: `metrics.jsonl`에 직접 append하므로 중단 시 잘린 최종 파일이 남아 `tmp → rename` 요구를 위반합니다. **수정:** 완료 단위별 임시 파일을 원자적으로 확정하고 최종 JSONL도 임시 파일에서 교체하세요.
- **MINOR** — `shells/others/physical_aware/_b20_frame.sh:18`: CSV의 헤더까지 prompt로 셉니다. 실제 10개인 `b5_eval_prompts.csv`를 `B20_N_PROMPTS=0`으로 지정하면 11개로 판단해 중단합니다. **수정:** `gen.read_prompts()`와 동일한 파서로 prompt 수를 계산하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 2 MINOR)