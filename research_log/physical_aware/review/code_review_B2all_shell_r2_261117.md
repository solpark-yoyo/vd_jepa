- **MAJOR** — [shells/common/physical_aware/B9.sh:38](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:38): 같은 해상도의 실행들이 `DATA/manifest.json`을 공유합니다. 단계별 `flock` 사이에 다른 실행이 clip 목록을 덮어쓰면, `B9_CLIPS=2` 실행이 다른 목록으로 학습할 수 있습니다. **수정:** 입력별 캐시를 분리하고 실행별 manifest를 고정하세요.

- **MAJOR** — [shells/common/physical_aware/B9.sh:129](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:129): 호출되는 `aux_data.model_id()`는 파일명·크기만 비교하므로, 크기가 같은 다른 `WAN_CKPT`에서도 이전 latent·prompt embedding을 재사용합니다. **수정:** VAE·text encoder·tokenizer의 내용 해시를 캐시 식별자에 포함하세요.

- **MAJOR** — [shells/common/physical_aware/B9.sh:134](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:134): `measure.py`의 완료 판정은 video ID만 확인합니다. 동일 경로의 학습 영상이 바뀌면 latent는 갱신되지만 이전 VJS로 `vjs_rw*` 가중치를 만들 수 있습니다. **수정:** 영상 내용 해시를 저장하고 변경된 영상의 점수를 다시 계산하세요.

- **MAJOR** — [shells/common/physical_aware/B9.sh:194](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:194): `clip_indices()`와 학습용 `frame_index()`의 `linspace` 때문에 `stride=6`이 실제로는 6·7 프레임 간격입니다. offline 헤더의 고정 4 fps 조건과 다릅니다. **수정:** 학습·평가 모두 `start + arange(T) * stride`로 인덱스를 계산하세요.

- **MAJOR** — [shells/common/physical_aware/B9.sh:163](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:163): trainer가 사용하는 `batch_of()`는 `n // bs` 뒤에 재셔플합니다. 예를 들어 clip 5개·batch 2이면 epoch마다 1개를 누락합니다. **수정:** 남은 표본을 다음 batch로 넘기는 `batch_of_v2()`를 사용하고 resume 버전을 구분하세요.

- **MAJOR** — [shells/online/physical_aware/run_B9.sh:7](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B9.sh:7), `shells/offline/physical_aware/run_B9.sh:7`: 실제 `b9_table.verdict()`는 헤더에 없는 `n_up > n_down`도 요구합니다. 차이가 `[0.5, -0.01 × 10]`이면 평균 양수·부호검정 `p=0.0117`이어도 이 추가 조건 때문에 탈락합니다. **수정:** 헤더·`TODO_CRITERION`·실제 판정식을 동일한 규칙으로 통일하세요.

- **MAJOR** — [shells/common/physical_aware/B9.sh:97](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:97): LoRA·학습 로그·loss 그림을 `ckpt/lora_ckpt/`에, latent·teacher cache를 38행의 `datasets/`에 기록하여 지정된 `workdir/` 밖에 결과를 씁니다. **수정:** 생성 산출물과 캐시의 출력 경로를 모두 `ROOT/workdir/` 아래로 옮기세요.

- **MINOR** — [shells/common/physical_aware/B9.sh:189](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:189): VideoPhy-2는 공식 subprocess가 전체 목록을 끝내야 CSV를 저장하므로, 중단 후 이미 평가한 영상들도 다시 처리합니다. **수정:** 영상별 또는 작은 청크별로 결과를 영속화하고 재개 시 제외하세요.

- **MINOR** — [shells/online/physical_aware/_cfg.sh:16](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/_cfg.sh:16): `DRY_RUN=1`에서도 `mkdir -p`를 실행하며, fallback은 `HOME/tmp`여서 지정 폴더 밖도 생성합니다. **수정:** 실제 실행에서만 `workdir/` 아래 임시 폴더를 생성하세요.

- **MINOR** — [shells/common/physical_aware/B9.sh:18](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B9.sh:18): `_todo.sh`가 ROOT로 이동한 뒤 상대 경로 `$0`로 detach합니다. 스크립트 폴더에서 `DETACH=1 bash ./run_B9.sh`로 실행하면 자식이 파일을 찾지 못합니다. **수정:** 작업 디렉터리를 변경하기 전에 실행 스크립트의 절대 경로를 저장하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 3 MINOR)