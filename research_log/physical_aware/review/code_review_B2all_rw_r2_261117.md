- `utils_local/lora_train/rw_weights.py:57` — **MAJOR**: 점수를 video 경로만으로 결합하여 교체된 clip의 이전 점수를 재사용하며, 동일한 원본 점수를 `scores_shuffle`로 넣어도 모든 가중치가 1로 통과합니다. 수정: clip 내용 지문과 측정 조건·`transform`을 검증하고 불일치 시 재측정하세요.
- `utils_local/lora_train/train.py:254` — **MAJOR**: 기본 `batch_size=1`에서 가중·비가중 gradient가 모두 clipping되면 `clip(w*g) ≈ clip(g)`가 되어 해당 step의 reward 가중 효과가 사라집니다. 수정: 여러 clip의 가중 gradient를 누적한 뒤 clipping하도록 변경하세요.
- `utils_local/lora_train/train.py:65` — **MAJOR**: `batch_of`가 `n // batch_size`마다 permutation을 교체해 나머지 clip을 버립니다(`n=5, bs=2`이면 epoch마다 1개 누락). 수정: `batch_of_v2`처럼 permutation을 이어 사용하고 sampler 버전을 `conf`에 기록하세요.
- `utils_local/lora_train/train.py:96` — **MAJOR**: checkpoint 식별자가 크기와 초 단위 `mtime`만 사용하여 같은 초에 같은 크기로 변경한 파일을 구분하지 못하고 잘못 재개하거나 완료로 건너뜁니다. 수정: checkpoint 내용 hash를 `ident`에 포함하세요.
- `utils_local/lora_train/train.py:168` — **MINOR**: `resume.pt` 설정 불일치를 검사하기 전에 기존 `conf.json`을 덮어씁니다. 수정: 재개 설정을 먼저 검증하고 통과한 경우에만 설정 파일을 저장하세요.
- `utils_local/lora_train/train.py:261` — **MINOR**: checkpoint 교체 후 CSV 기록 전에 중단되면 재개가 해당 step을 건너뛰어 학습 로그가 영구 누락됩니다. 수정: checkpoint에 해당 로그 행도 저장하고 재개 시 step 기준으로 복구하세요.
- `utils_local/lora_train/train.py:176`, `utils_local/lora_train/train.py:202` — **MINOR**: 기본 B9 실행에서 teacher cache는 `datasets/`, 학습 로그·곡선은 `ckpt/lora_ckpt/`에 기록되어 지정한 `workdir/` 저장 규칙을 위반합니다. 수정: 결과·cache 저장 경로를 `workdir/` 아래로 분리하고 검증하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 3 MINOR)