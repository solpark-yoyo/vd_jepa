- **MAJOR** — [utils_local/lora_train/train.py:240](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/train.py:240): `--limit` 밖의 CSV 행에 같은 stem이 있으면 경로가 덮어써져 REPA teacher가 다른 영상을 읽습니다. **수정:** 선택된 `manifest["src"][stem]["path"]`로 경로를 구성하세요.

- **MAJOR** — [utils_local/lora_train/rw_weights.py:50](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/rw_weights.py:50): CogVideoX에서도 원본 영상 경로를 그대로 내보내 `window=start`로 측정하므로 학습 프레임과 reward 프레임이 다릅니다(245프레임 영상: 학습 `0,5,…,240`, 측정은 앞부분). **수정:** CogVideoX 전처리와 동일하게 샘플링한 프레임으로 reward를 계산하세요.

- **MAJOR** — [utils_local/jepa_reward/aux_data.py:249](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/aux_data.py:249), [utils_local/lora_train/cogvideox.py:221](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/cogvideox.py:221), [utils_local/lora_train/losses/repa.py:302](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/losses/repa.py:302): 설정 A→B 재계산에서 `.pt` 교체 직후 중단되면 A의 지문이 남아, A로 재실행할 때 B 결과를 재사용합니다(REPA는 eager 경로). **수정:** 덮어쓰기 전에 기존 완료 지문을 디스크에서도 무효화하거나 결과와 지문을 한 파일에 원자적으로 저장하세요.

- **MAJOR** — [utils_local/jepa_reward/aux_data.py:185](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/aux_data.py:185): 기본 Wan 경로의 `model_id`는 파일명·크기만 사용하므로 같은 구조의 다른 가중치로 바꿔도 이전 latent·embedding을 완료된 것으로 인정합니다. **수정:** 기본 경로에서도 checkpoint 내용 지문을 사용하세요.

- **MAJOR** — [utils_local/jepa_reward/aux_data.py:84](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/aux_data.py:84): `clip_fp`에 `root`가 없어 `--root`를 바꿔도 상대 경로·크기·mtime이 같으면 이전 데이터의 latent를 재사용합니다. **수정:** 해석된 원본 절대 경로를 완료 판정 지문에 포함하세요.

- **MAJOR** — [utils_local/lora_train/rw_weights.py:74](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/rw_weights.py:74): `condition.json`이 없으면 검사를 생략하고 `source.json`은 비교하지 않아, 다른 영상 root나 checkpoint에서 얻은 점수끼리 contrastive reward를 계산할 수 있습니다. **수정:** 조건 메타데이터를 필수화하고 `data_root`·`model_fingerprint`의 일치를 확인하세요.

- **MAJOR** — [utils_local/jepa_score/merge_scores.py:33](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/merge_scores.py:33): 목록의 ID 대신 개수만 비교하므로 이전 영상의 점수가 누락분을 채우면 잘못된 합본을 성공 처리합니다. **수정:** 중복 제거한 요청 video 집합의 포함 여부를 검사하고 해당 ID만 출력하세요.

- **MINOR** — [utils_local/lora_train/train.py:318](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/train.py:318): step 10의 로그가 `"1"`까지만 기록된 채 중단되면 재개 시 정상 step 1로 남고 다음 행과 붙어 로그가 손상됩니다. **수정:** 마지막 불완전 행을 제거하고 `LOG_COLS`와 열 수가 일치하는 행만 보존하세요.

- **MINOR** — [utils_local/lora_train/train.py:279](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/lora_train/train.py:279), [utils_local/physical_aware/b18_train.py:202](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b18_train.py:202): REPA cache는 입력 데이터 폴더에, B18 `clean_feats`는 LoRA 출력 폴더에 저장되어 기존 호출에서는 `datasets/`·`ckpt/`에 생성됩니다. **수정:** feature cache 경로를 `workdir/` 아래로 분리하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)