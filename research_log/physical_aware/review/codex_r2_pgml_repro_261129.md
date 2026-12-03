- `utils_local/lora_train/losses/motion.py:25` — **MAJOR** — `SCALE_U_MIN=0.02`가 논문식의 `u_min=0`과 다른 scaling loss를 적용하므로, 논문 설정을 쓰거나 이 차이를 실험 축소 외의 변경으로 명시하세요.
- `utils_local/physical_aware/pgml_repro.py:168` — **MAJOR** — arm 간 `idx` 집합만 비교하고 JSON 집계와 per-video 점수·domain의 일치 여부를 확인하지 않아, 중단 등으로 서로 다른 세대의 파일이 섞이면 판정과 CI가 다른 데이터를 사용할 수 있습니다. per-video에서 집계를 재계산하고 중복·domain·예상 prompt 집합을 검증하세요.
- `utils_local/lora_train/train.py:273` — **MAJOR** — 재개·완료 판정에 학습 및 loss 코드의 지문이 없어 구현을 바꾼 뒤에도 이전 LoRA를 건너뛰거나 이전 checkpoint에서 다른 계산을 이어갈 수 있습니다. 관련 코드 지문을 `conf`에 포함해 변경 시 재사용을 거부하세요.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:32` — **MAJOR** — `T=9`도 허용해 latent가 3프레임이면 translation loss가 입력과 무관한 상수로 퇴화합니다. 학습 전 latent window 길이를 검증하고 최소 5프레임 미만을 거부하세요.
- `utils_local/physical_aware/pgml_repro.py:83` — **MAJOR** — `PG_N<160`에서 각 domain의 앞부분만 선택하는데 prompt가 물리 법칙별로 정렬되어 있어 축소 표본이 특정 현상에 편중됩니다. 고정 seed로 물리 법칙 또는 category까지 층화해 추출하세요.
- `shells/online/exp_main/pgml_repro/pgml_components_match_paper_table5.sh:32` — **MINOR** — `EPOCHS=0`을 허용하면 `train.py`가 기본 `steps=2`로 학습합니다. `EPOCHS`를 양수로 검증하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)