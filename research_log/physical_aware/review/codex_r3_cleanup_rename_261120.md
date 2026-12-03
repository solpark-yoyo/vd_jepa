- **MAJOR** — `utils_local/check/rename_shells_261120.py:88`: 실행 Python 파일을 치환에서 제외해 `third_party` 이동 후 `videophy_eval.TP`, `vrepa_gen.OFFICIAL`, `physvid_gen.OFFICIAL` 등이 삭제된 옛 경로를 읽습니다. **수정:** 실행 경로도 갱신하고 기존 코드 지문과의 resume 호환성을 처리하세요.
- **MAJOR** — `utils_local/check/rename_shells_261120.py:247`: `--diff_dir .`는 `--apply` 없이 기존 파일 73개를 덮어쓰며 실행 중 검사도 우회합니다. **수정:** preview 출력을 `workdir/` 내 별도 디렉터리로 제한하고 원본 경로와의 중첩을 거부하세요.
- **MAJOR** — `utils_local/check/rename_shells_261120.py:135`: 본체 이동 직후 중단하면 남은 앞단을 본체로 취급하여 재실행이 목적지 충돌로 종료됩니다(B7에서 재현). **수정:** 목적지 본체를 검증한 뒤 남은 앞단을 삭제 대상으로 분류하세요.
- **MAJOR** — `shells/others/check/preflight_official.sh:39`: tokenizer는 설정 파일만 검사하므로 CogVideoX의 필수 `spiece.model`이 없어도 통과하며, 45행은 빈 단일 가중치도 허용합니다. **수정:** 모델별 필수 tokenizer 파일과 모든 가중치의 존재·비어 있지 않음을 검사하세요.
- **MINOR** — `utils_local/check/rename_shells_261120.py:222`: 원래 mode를 유지해 `count_openvid_clips.sh`의 실행 안내를 실제 목적지인 `shells/others/check/` 대신 `shells/offline/check/`로 바꿉니다. **수정:** mode가 바뀌는 항목은 TSV의 전체 목적지 경로로 치환하세요.
- **MINOR** — `shells/others/check/check_layout.sh:17`: `pipefail`이 없고 process substitution의 실패도 확인하지 않아 한쪽 탐색이 실패해도 나머지만 검사하고 성공할 수 있습니다. **수정:** `pipefail`을 설정하고 `find` 종료 상태를 부모 shell에서 확인하세요.
- **MINOR** — `shells/online/physical_aware/adhoc/b2c_vp10.sh:18`, `shells/online/physical_aware/adhoc/b3_metrics.sh:14`: `$ROOT`, `$PY`, `$L` 등의 미인용 확장 때문에 ROOT나 HOME에 공백이 있으면 명령 인자가 분리됩니다. **수정:** 경로 확장을 인용하고 선택적 `--lora` 인자는 배열로 구성하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 3 MINOR)