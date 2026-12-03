- **MAJOR** — `shells/common/physical_aware/B9.sh:32`: `COND`에 lr·rank·λ·평가 prompt 등 설정이 빠져, 설정을 바꿔 학습해도 이전 영상·평가를 재사용합니다. **수정:** 전체 설정과 입력·모델 해시로 결과 경로를 구분하고 재사용 전에 검증하세요.
- **MAJOR** — `utils_local/physical_aware/b9_table.py:96`: 요약 PC는 `score≥0.5` 비율인데 검정은 원점수로 수행합니다. 8짝 모두 `0.1→0.2`이면 PC 비율은 그대로지만 ‘예’가 나옵니다. **수정:** 요약·검정·헤더의 PC/SA 정의를 일치시키세요.
- **MAJOR** — `shells/common/physical_aware/B9.sh:136`: `sa["mean_diff"] or 0`이 SA 결측을 비열화로 처리하여 SA 관측이 전혀 없어도 ‘예’가 가능합니다. **수정:** 필수 지표의 유효 공통 짝 수와 결측을 검사하고 부족하면 ‘판단 불가’로 처리하세요.
- **MAJOR** — `utils_local/lora_train/losses/aprx_vjs.py:49`: clamp 이후 텐서를 미분 대상으로 삼고 decoder VJP에는 clamp 미분을 반영하지 않아, 포화 픽셀에도 잘못된 gradient가 전달됩니다. **수정:** `gpix`에 clamp 미분 마스크를 적용한 뒤 VJP를 계산하세요.
- **MAJOR** — `utils_local/lora_train/train.py:71`: 재개 설정이 checkpoint·data의 basename과 stems만 비교하며 `vjepa`도 누락하여, 다른 모델·caption·latent로 바뀌어도 완료로 건너뛰거나 이어 학습합니다. **수정:** 실제 모델과 학습 입력의 식별자·내용 해시를 `conf`에 포함하세요.
- **MAJOR** — `shells/common/physical_aware/B9.sh:30`, `utils_local/lora_train/losses/repa.py:253`: latent·teacher 캐시가 checkpoint 및 원본 clip 변경을 검증하지 않아 새 실험에도 이전 특징을 사용합니다. **수정:** 모델·clip·전처리 설정 해시를 캐시 키와 manifest에 넣고 불일치 시 재계산하세요.
- **MAJOR** — `utils_local/physical_aware/b9_table.py:97`: PC의 `gate=False`를 움직임 보정에도 전달해 `valid_frac=0`인 `u_mag`까지 판정에 사용합니다. **수정:** 움직임 보정에서는 대상 지표와 별개로 양쪽 `u_mag`의 유효성을 검사하세요.
- **MAJOR** — `utils_local/lora_train/train.py:162`: 기본 `B9_BATCH=1`에서 양수 가중치가 분자·분모에서 상쇄되어 `vjs_rw`가 `base`와 같은 학습을 합니다. **수정:** 배치 내부 합 대신 데이터 전체의 고정 정규화 상수를 사용하세요.
- **MAJOR** — `utils_local/lora_train/losses/vjs_rw.py:12`: 0·NaN·inf 가중치를 허용하며, 가중치 합이 0이면 loss가 NaN이 되어 optimizer와 checkpoint까지 오염됩니다. **수정:** 가중치의 유한성·비음수성과 배치 합의 양수 여부를 검증하고 비정상 gradient 저장을 차단하세요.
- **MAJOR** — `utils_local/lora_train/losses/vjs_rw.py:25`: `sorted(self.w.items())`의 tuple이 JSON에서 list로 바뀌어, 완료된 `vjs_rw`를 같은 명령으로 재실행해도 설정 불일치로 종료합니다. **수정:** `conf`를 처음부터 JSON과 동일한 list 구조로 만드세요.
- **MAJOR** — `shells/common/physical_aware/B9.sh:48`: LoRA·학습 로그·곡선을 `${ORI_DIR}/ckpt`에, 생성 캐시를 `${ORI_DIR}/datasets`에 기록하여 지정된 `workdir/` 출력 규칙을 벗어납니다. **수정:** 생성 산출물의 쓰기 경로를 `${ROOT}/workdir/` 아래로 옮기세요.
- **MINOR** — `shells/online/physical_aware/_cfg.sh:16`: `DRY_RUN=1`에도 `mkdir`를 실행하며, TMPDIR fallback과 기본 `GPU_LOCK`은 `${HOME}/tmp`에 씁니다. **수정:** 디렉터리 생성을 DRY_RUN으로 차단하고 임시·lock 경로를 `workdir/` 아래에 두세요.
- **MINOR** — `shells/common/physical_aware/_todo.sh:35`: ROOT로 이동한 뒤 상대경로 `$0`를 재실행하므로, 하위 폴더에서 실행한 `DETACH=1 bash run_B9.sh`가 실패합니다. **수정:** `cd` 전에 실행 스크립트의 절대경로를 저장하세요.
- **MINOR** — `utils_local/lora_train/train.py:93`: 완료 여부를 `.json`만으로 판단하여 `lora.safetensors`가 없어도 성공으로 건너뜁니다. **수정:** 가중치 파일도 확인하고 없으면 `resume.pt`에서 복구하세요.
- **MINOR** — `shells/common/physical_aware/B9.sh:23`: `B9_ARMS`에서 `videorepa`를 제외해도 teacher 가중치를 필수 검사하여 불필요하게 실행을 막습니다. **수정:** 선택된 arm에 필요한 teacher만 검사하세요.

VERDICT: REVISE (0 CRITICAL, 11 MAJOR, 4 MINOR)