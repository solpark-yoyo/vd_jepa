- **MAJOR** — `utils_local/lora_train/cogvideox.py:229`: 기본 tiling에서 forward는 tiled decode, VJP는 비타일 `vae.decoder`를 사용해 잘못된 gradient를 계산합니다(CPU 재현 상대오차 약 0.84). **수정:** 동일한 tile·overlap·blend 연산을 VJP에도 적용하세요.
- **MAJOR** — `utils_local/jepa_reward/gen.py:174`: `gen_conf.json` 없는 기존 Wan 결과를 CogVideoX 설정으로 등록하고 완료 처리할 수 있습니다. **수정:** CogVideoX에서는 출처를 검증할 수 없는 기존 결과의 자동 채택을 거부하세요.
- **MAJOR** — `utils_local/jepa_reward/gen.py:179`: `--limit_prompts`로 목록을 줄이면 제외된 파일의 prompt 기록이 사라져, 이후 변경된 prompt에도 옛 영상·embedding을 재사용합니다. **수정:** 파일별 prompt 지문을 영구 보존하고 건너뛰기 전에 비교하세요.
- **MAJOR** — `utils_local/lora_train/cogvideox.py:273`: 출력과 gradient에 영향을 주는 `vae_tiling`이 학습 `conf`와 prep manifest에서 빠져, 설정을 바꿔도 재개·캐시 재사용을 허용합니다. **수정:** CogVideoX 학습·전처리 지문에 tiling 설정을 포함하세요.
- **MAJOR** — `utils_local/lora_train/cogvideox.py:129`: 가져온 `model_id()`는 파일명·크기만 비교하므로 같은 크기의 다른 VAE/T5 가중치에서도 옛 latent·embedding을 재사용합니다. **수정:** CogVideoX 전처리 지문에 가중치·설정의 내용 hash 또는 검증 가능한 revision을 포함하세요.
- **MAJOR** — `utils_local/lora_train/cogvideox.py:142`: prep은 CSV를 현재 폴더 기준으로 읽지만 상대경로 그대로 저장하고, 학습은 이를 `clip_root` 기준으로 읽어 `--root`가 다르면 REPA가 잘못된 CSV를 읽거나 실패합니다. **수정:** CSV 절대경로와 영상 root를 manifest에 따로 저장하고 학습에서 사용하세요.
- **MINOR** — `utils_local/lora_train/train.py:205`: 기본 teacher cache가 입력 `--data` 아래에 생성되어 H100 설정에서는 `datasets/`에 학습 중 파일을 씁니다. **수정:** 실행 설정에서 `--teacher_cache`를 `workdir/` 아래로 명시하세요.
- **MINOR** — `utils_local/lora_train/train.py:327`, `utils_local/jepa_reward/gen.py:249`: 직접 실행 시 SIGTERM·KeyboardInterrupt를 “중단”으로 기록하지 않으며, Python 프로세스만 SIGTERM으로 종료하면 shell에서 실패로 분류됩니다. **수정:** 신호·예외를 처리해 중단 상태를 기록하고 종료코드 130으로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 6 MAJOR, 2 MINOR)