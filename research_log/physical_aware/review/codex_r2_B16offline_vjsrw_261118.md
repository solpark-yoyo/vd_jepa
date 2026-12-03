- **MAJOR** — `shells/offline/main_results/run_B16.sh:187`: `B16_SETTING`이 달라도 서로 다른 `DATA`가 같은 LoRA 경로를 공유합니다. 순차 실행은 trainer 설정 불일치로 실패하고, 동시 실행은 별도 잠금을 통과해 `resume.pt`에 충돌합니다. **수정:** `DATA` 절대경로를 `hp` 해시에 포함하고 LoRA 경로에도 잠금을 적용하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:161`: `B16_RW_WINDOW`에 반복된 `../`를 넣으면 `measure`의 인자 검증 전에 `rw_list`가 `workdir/` 밖에 `list.csv`를 씁니다. **수정:** 경로 조립 전에 window 열거값과 JT·FPS 숫자값을 검증하세요.
- **MAJOR** — `shells/offline/main_results/run_B16.sh:140`: `B16_GEN_BATCH`가 재개 조건에서 빠져, 부분 생성 후 batch를 바꿔도 기존 mp4를 건너뛰며 다른 생성 설정의 결과를 합칩니다. **수정:** `B16_GEN_BATCH`를 `COND_TXT`에 포함해 변경 시 중단하세요.
- **MINOR** — `shells/offline/main_results/run_B16.sh:226`: 허용된 `B16_SETTING=x=1`은 `vrepa_table`의 `rsplit("=", 1)` 때문에 평가 경로가 `1/eval/<arm>`으로 잘려 표 생성에 실패합니다. **수정:** setting에서 `=`를 금지하거나 표 인자를 첫 `=`에서 분리하세요.
- **MINOR** — `shells/offline/main_results/run_B16.sh:205`: Wan 평가 caption은 원문의 마침표를 유지하지만 공식 VideoREPA와 CogVideoX는 `split(".")[0]`을 적용해 SA 평가 입력이 다릅니다. **수정:** Wan caption에도 동일한 `eval_caption` 정규화를 적용하세요.
- **MINOR** — `utils_local/check/tests/physbench/test_b16_offline.py:35`: 외부 `B16_RW_BETA=0.5`를 상속하면 두 실행이 같은 조건이 되어 정상 코드에서도 테스트가 실패합니다. **수정:** 외부 `B16_*`를 제거하고 기준 β와 arm을 명시하세요.
- **MINOR** — `utils_local/check/tests/physbench/test_b16_offline.py:39`: 전체 명령 비교는 `--rw_weights` 파일명만 달라도 통과하므로, 검사하려는 LoRA `hp` 분리를 검증하지 못합니다. **수정:** 두 학습 명령의 `--out` 값만 추출해 비교하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 4 MINOR)