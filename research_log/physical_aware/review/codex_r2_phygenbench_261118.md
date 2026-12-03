- **MAJOR** — `utils_local/physbench/phygenbench_eval.py:87`: `_MC` 패치가 불필요한 `OpenAI(api_key="")` 초기화를 남겨, 현재 `phygen` 패키지에서는 관리자 키 없이 2단계가 인증 오류로 중단됩니다. **수정:** 작업공간 복사본에서 해당 클라이언트 초기화를 제거하세요.
- **MAJOR** — `utils_local/physbench/phygenbench_eval.py:290`: 지문이 `snapshots`만 검사하므로 `refs/main`을 이미 캐시된 다른 revision으로 바꾸면 평가기가 달라져도 기존 점수를 재사용·혼합합니다. **수정:** 실제 로드할 revision을 고정하고 지문에 포함하세요.
- **MAJOR** — `utils_local/physbench/phygenbench_eval.py:393`: `2_multi_clip` 검증 분기가 없어 프레임 추출에 실패한 160행도 `.done`으로 처리됩니다. 이후 LLaVA가 실패해도 재개 시 잘못된 2단계를 계속 건너뜁니다. **수정:** 필요한 이미지·`CLIP_Index`·retrieval 점수를 검사한 뒤 완료 표시를 쓰세요.
- **MAJOR** — `utils_local/physbench/phygenbench_eval.py:324`: 기록이 UTF-8 문자 중간에서 끊기면 줄 순회 중 `UnicodeDecodeError`가 발생해 마지막 불완전 행 복구와 이어 하기가 실패합니다. **수정:** 바이너리로 행을 읽고 완전한 행만 디코딩하여 손상된 꼬리를 제거하세요.
- **MAJOR** — `utils_local/physbench/physical_aware_eval.py:52`: `target_dir`만 검사하므로 하위 `eval`·`record`가 외부 심볼릭 링크이면 검사에 통과하고 `workdir/` 밖에 결과를 씁니다. **수정:** 실제 출력 경로 각각의 `realpath`가 허용 폴더 내부인지 검사하세요.
- **MINOR** — `utils_local/physbench/phygenbench_eval.py:475`: Python 실행 파일 경로는 절대 경로로 변환하지 않아 상대 경로가 사전 검사를 통과해도 작업공간으로 `cwd`를 바꾼 뒤 실행에 실패합니다. **수정:** `phygen_python`과 `phygen_iv2_python`도 사전 검사 전에 절대 경로로 변환하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)