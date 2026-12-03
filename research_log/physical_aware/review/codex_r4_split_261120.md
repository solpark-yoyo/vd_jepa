- `utils_local/check/rename_shells_261120.py:341` — **MAJOR**: `--third_party`는 디렉터리를 옮기지만 실험 Python은 수정 대상에서 제외되어 `vrepa_gen`, `videophy_eval` 등이 계속 사라진 옛 경로를 읽습니다. **수정:** 경로·code 지문 보존이 필요한 이번 묶음에서는 해당 옵션을 거부하세요.
- `shells/others/physical_aware/_todo.sh:71` — **MAJOR**: 문자열을 그대로 `printf`에 넣어 제목의 `"`나 경로의 역슬래시만으로 결과 JSON이 깨집니다(`a "quoted" title`로 재현). **수정:** `json.dump(..., allow_nan=False)`로 직렬화한 뒤 원자적으로 교체하세요.
- `shells/others/check/smoke.sh:13` — **MAJOR**: 호출하는 legacy `run_B1.sh:31`이 `DRY_RUN=1`에서도 `mkdir -p "${B1_OUT}"`을 실행하며, 이름 변경 후에도 그대로 남습니다. **수정:** 해당 디렉터리 생성에도 `DRY_RUN` 조건을 적용하세요.
- `utils_local/check/split_vs_shells_261120.py:113` — **MAJOR**: 확정 진입점인 `<area>/run_all.sh` 대신 `all_methods.sh`만 생성하여 요청한 경로로 실행하면 실패합니다. **수정:** 영역 실행 파일과 생성 헤더를 `run_all.sh`로 맞추세요.
- `research_log/shell_split_map_261120.tsv:107` — **MINOR**: 본 표 밖의 `motion_loss_lora_improves_phys.sh`를 `spectral/ours`로 보내며, offline 대응인 128행도 동일하게 확정 분류를 어깁니다. **수정:** 두 목적지를 `vjs/ours`로 변경하세요.
- `shells/others/check/smoke.sh:20` — **MINOR**: 헤더는 online·offline의 exit `4`도 허용하지만 실제 판정은 실패로 처리합니다. **수정:** 허용 집합에 `4`를 추가하거나 헤더의 판정 규칙을 실제 조건에 맞추세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 2 MINOR)