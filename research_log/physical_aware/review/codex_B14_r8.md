- [utils_local/lora_train/train.py:126](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/train.py:126) **MAJOR** — `ident.data.hash`에 사용하지 않는 clip의 `manifest.src`까지 포함합니다. B9가 공유 cache에 clip을 추가하면 B14의 실제 학습 입력이 그대로여도 resume·`B14_REF_CONF` 검사가 실패합니다. **수정:** `src`를 선택된 `stems`로 제한해 hash하고 기존 식별자와의 호환 처리를 추가하세요.

- [utils_local/lora_train/train.py:172](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/train.py:172) **MAJOR** — 완료된 LoRA를 다른 `--log_dir`에서 재사용하면 로그를 확인·복구하지 않고 성공을 반환합니다. 같은 학습 설정을 online/offline에서 공유할 경우 새 record 폴더에 `train_log.csv`가 없어 B14의 loss 검사에서 중단됩니다. **수정:** checkpoint에 로그 위치 또는 이력을 기록하고 재사용 시 요청된 `log_dir`에 완전한 로그를 복구하세요.

- [shells/online/physical_aware/run_B14.sh:20](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B14.sh:20) **MINOR** — `DRY_RUN=1`에서도 source된 `_cfg.sh:16`이 `mkdir -p`를 실행하며, fallback인 `~/tmp`가 없으면 프로젝트 밖에 디렉터리를 생성합니다. **수정:** 디렉터리 생성을 `DRY_RUN != 1`로 보호하고 임시 경로를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)