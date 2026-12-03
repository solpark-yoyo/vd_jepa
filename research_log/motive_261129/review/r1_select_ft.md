- **MAJOR — [select.py:142](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:142):** pool과 query의 `hp_fp`를 비교하지 않아 서로 다른 Fastfood 투영 seed·모델·timestep으로 만든 gradient도 내적한다. **수정:** 두 NPZ에 `hp_fp`가 있고 서로 같은지 검증한다.

- **MAJOR — [select.py:143](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/select.py:143):** query gradient를 원래 목록과 대조하지 않아 짧은 영상이 gradient merge에서 빠져도 나머지만으로 majority vote를 완료한다. **수정:** `queries.csv`를 입력받아 ID와 유형별 개수가 모두 일치하는지 확인한다.

- **MAJOR — [lists.py:103](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/lists.py:103):** caption의 키워드만으로 query를 확정해 정적 장면이나 다른 의미의 영상이 섞일 수 있으며, 통제된 동작 영상을 생성·검수한 [논문의 query 구성](https://arxiv.org/html/2601.08828)과 다르다. **수정:** 실제 영상을 검수해 유형별 query 목록을 고정하고 논문의 query를 대체한 실험임을 명시한다.

- **MAJOR — [common.py:46](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/common.py:46):** 원본 지문이 영상의 상대 경로와 크기만 포함하므로 같은 크기의 다른 영상으로 교체하거나 `video_root`를 바꿔도 이전 latent와 mask를 재사용할 수 있다. **수정:** 영상 콘텐츠 해시와 원본 식별자를 지문에 포함한다.

- **MAJOR — [finetune.py:107](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:107):** latent 지문에 쓰는 `wan.file_fp`는 파일 앞뒤만 해시하므로 중간 데이터가 바뀌어도 완료된 학습을 건너뛰거나 이전 checkpoint에서 이어갈 수 있다. **수정:** latent 전체의 콘텐츠 해시를 사용한다.

- **MAJOR — [finetune.py:156](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:156):** `global_batch`가 `num_gpus`로 나누어떨어져야 하므로 예를 들어 `global_batch=4`, `num_gpus=3`은 실행되지 않아 임의의 GPU 수를 지원하지 않는다. **수정:** 불균등 분배와 빈 rank의 dummy 연산을 지원한다.

- **MAJOR — [finetune.py:281](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:281):** full FT에서 여러 GPU는 FSDP의 BF16 parameter를 사용하고 한 GPU는 FP32 parameter와 autocast를 사용하므로 GPU 수에 따라 gradient 정밀도와 학습 결과가 달라진다. **수정:** 두 경로의 연산·gradient 정밀도를 맞추고 GPU 수를 바꾼 실행과 재시작을 검증한다.

- **MAJOR — [finetune.py:186](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/finetune.py:186):** 여러 GPU의 자식 프로세스만 `cwd=ROOT`로 실행해 상대 입력·출력 경로가 단일 GPU 실행 및 부모의 로그 경로와 다르게 해석된다. **수정:** 자식의 작업 디렉터리를 유지하거나 실행 전에 모든 경로를 절대 경로로 변환한다.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 0 MINOR)