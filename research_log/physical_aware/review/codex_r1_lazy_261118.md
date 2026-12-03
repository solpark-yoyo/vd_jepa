- **MAJOR** — `utils_local/jepa_reward/aux_data.py:192`, `utils_local/lora_train/cogvideox.py:175`: `_meta` 불일치에도 legacy fallback을 실행해, shard가 다른 모델로 덮어쓴 latent를 이전 모델의 결과로 승인합니다. **수정:** `_meta`가 없는 경우에만 fallback을 허용하고, 불일치는 재계산하거나 거부하세요.
- **MAJOR** — `utils_local/lora_train/losses/repa.py:314`: feature를 먼저 덮어쓰고 지문은 200개마다 저장하여, 설정 변경 중 중단되면 새 feature가 이전 설정의 캐시로 재사용됩니다. **수정:** feature와 지문을 같은 `.pt`에 넣어 원자적으로 교체하세요.
- **MAJOR** — `utils_local/jepa_reward/aux_data.py:179`: Wan의 `model_id`는 파일명·크기만 비교하므로 같은 크기의 VAE/T5 가중치로 교체해도 기존 latent·embedding을 재사용합니다. **수정:** Wan에도 가중치 내용 해시를 적용하세요.
- **MAJOR** — `utils_local/lora_train/lazy_data.py:102`, `utils_local/check/tests/lora_train/test_lazy_data.py:80`: 앞뒤 1 MiB만 검사하므로 파일 중간의 latent·embedding 변경을 놓쳐 잘못된 resume·완료 생략·clean feature 재사용을 허용하며, 테스트도 이를 정상으로 인정합니다. **수정:** 전체 내용 해시로 검증하고 중간 변경 시 재사용을 거부하도록 테스트하세요.
- **MAJOR** — `utils_local/jepa_reward/aux_data.py:201`, `utils_local/lora_train/train.py:239`: Wan manifest가 영상 `root`를 저장하지 않고 상대 CSV 경로를 유지하여, 실행 폴더와 영상 root가 다르면 REPA가 CSV·영상을 잘못된 위치에서 읽습니다. **수정:** 모든 backbone에서 `clips`와 `root`를 절대 경로로 저장하세요.
- **MINOR** — `utils_local/lora_train/train.py:279`: 기본 teacher 캐시가 입력 `data` 아래에 생성되어, `data`가 `datasets/`이면 지정된 `workdir/` 밖에 결과를 씁니다. **수정:** 기본 캐시를 `workdir/<ckpt>/_data/physical_aware/repa_teacher/`로 지정하세요.

파일은 수정하지 않았습니다. 캐시 오승인은 메모리 모형으로 재현했으며, `torch`·`pytest` 미설치로 전체 테스트는 실행하지 못했습니다.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)