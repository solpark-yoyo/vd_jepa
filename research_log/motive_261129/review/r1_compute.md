- **MAJOR — `utils_local/motive/latents.py:100`, `utils_local/motive/flow.py:144`**: 변경된 입력이 frame 부족으로 skip되어도 이전 `.pt`·`.npz`가 남아 `grads`가 오래된 입력을 사용할 수 있습니다. **수정:** skip 시 기존 산출물과 메타데이터를 무효화하고 downstream에서 현재 지문을 검증하세요.
- **MAJOR — `utils_local/motive/grads.py:192`**: latent skip을 전파할 때 이전 gradient를 남기고, `merge`는 skip보다 기존 `.npy`·`.json`을 우선해 제외된 clip을 다시 포함할 수 있습니다. **수정:** skip 시 기존 gradient를 무효화하고 `merge`에서 현재 skip과 지문을 검증하세요.
- **MAJOR — `utils_local/motive/grads.py:262`**: frame 부족 clip을 `merge`에서 빼지만, 후속 `select`는 원래 pool의 모든 id를 요구하므로 짧은 pool clip이 하나라도 있으면 선택 단계가 실패합니다. **수정:** 유효한 clip으로 pool 목록을 확정하고 모든 arm이 그 목록을 사용하게 하세요.
- **MAJOR — `utils_local/motive/common.py:44`**: 영상 지문이 상대 경로와 크기뿐이어서 다른 `video_root`의 동명·동일 크기 영상이나 같은 크기로 교체된 영상을 재개 시 오인합니다. **수정:** 원본 출처와 콘텐츠 지문을 포함하세요.
- **MAJOR — `utils_local/motive/latents.py:73`**: `AD.model_id`가 기본적으로 VAE·T5·tokenizer의 파일명과 크기만 비교해 같은 크기의 다른 checkpoint에도 이전 latent를 재사용합니다. **수정:** checkpoint 콘텐츠 지문을 사용하세요.
- **MAJOR — `utils_local/motive/grads.py:215`**: latent shape 검사가 worker의 미완료 항목에만 적용되어, shape가 다른 clip이 shard나 완료 항목에 나뉘면 서로 다른 `ε_fix`로 계산하면서 성공할 수 있습니다. **수정:** pool·query 전체의 shape를 재개와 shard 분할 전에 공통으로 검증하세요.
- **MAJOR — `utils_local/motive/fastfood.py:7`**: [논문 Eq. 8](https://arxiv.org/html/2601.08828)의 `S`는 대각 rescaling인데 이를 스칼라로 간주해 생략하므로 cosine이 보존된다고 단정할 수 없습니다. **수정:** `S`의 정의를 확인해 구현하거나 이 투영을 논문과 다른 변형으로 명시하고 검증하세요.
- **MINOR — `utils_local/motive/flow.py:45`, `utils_local/motive/latents.py:92`**: 단일 GPU에서 `--device cuda:1`을 지정해도 AllTracker 내부와 encoder가 기본 CUDA 장치를 사용해 장치 불일치 또는 잘못된 GPU 사용이 발생합니다. **수정:** 요청한 장치를 기본 CUDA 장치로 설정하거나 encoder와 tracker에 일관되게 전달하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 1 MINOR)