- `shells/others/physical_aware/vjs_bon_body.sh:43` — **MAJOR**: 잠금은 후보 묶음별이지만 arm 출력 경로에는 `B24_SEED_STRIDE`가 없어, stride가 다른 동시 실행이 같은 결과와 평가 파일을 쓸 수 있습니다. 수정: 공유 arm 출력 경로를 기준으로 조건 검사 전에 잠그거나 stride별로 출력을 분리하세요.
- `utils_local/jepa_reward/gen.py:89` — **MAJOR**: 생성 조건에 `batch_size`가 없어 다른 batch 크기로 재개하면 같은 seed에서도 달라지는 영상이 기존 결과와 섞입니다. 수정: `batch_size`를 조건 지문에 포함하고 불일치 시 중단하세요.
- `utils_local/jepa_reward/gen.py:89` — **MAJOR**: checkpoint 지문에서 `model_index.json`을 제외해 `expand_timesteps` 등 pipeline 설정이 바뀌어도 기존 영상을 재사용할 수 있습니다. 수정: pipeline 설정 파일도 checkpoint 지문에 포함하세요.
- `shells/others/physical_aware/vjs_bon_body.sh:193` — **MAJOR**: 공식 설정의 구축 기준에는 VideoPhy-2가 필요하지만 `B24_VP2=0`이어도 완료 판정을 `예`로 기록합니다. 수정: 공식 설정에서 VideoPhy-2를 필수로 하거나 비활성 시 미완료로 판정하세요.
- `shells/others/physical_aware/vjs_bon_body.sh:184` — **MINOR**: GPU 수를 바꿔 재개하면 과거 단계 시간에도 현재 GPU 수를 곱해 GPU 시간을 잘못 집계합니다. 수정: 단계별 GPU 수를 기록하고 각 단계의 GPU 시간을 합산하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)