- **MAJOR** — `shells/others/physical_aware/B21.sh:28`: B20 이후 영상이 교체되어도 파일명·설정만 확인하여 옛 VJS와 새 영상의 PC·WMReward를 비교할 수 있습니다. **수정:** 평가 전에 `check_fp(..., write=False)`로 B20 영상 지문을 대조하고 불일치하면 중단하세요.
- **MAJOR** — `utils_local/physbench/videophy_eval.py:78`, `:96`: 점수를 최종 CSV에 직접 append하므로 중단 시 잘린 행을 재사용합니다. 실제로 개행 없이 잘린 `0.`이 `0.0`으로 인정됩니다. **수정:** 공식 출력을 임시 파일로 받고 완료된 결과만 병합하여 `tmp → rename`으로 확정하세요.
- **MAJOR** — `utils_local/physical_aware/b21_corr.py:158`: 동일 prompt·공통 seed의 종속 표본을 독립 표본으로 취급하여 MWU p값을 판정에 사용합니다. 동일 자료를 10번 복제하면 p가 `0.333`에서 `2.52e-8`로 감소합니다. **수정:** U 통계량의 p값도 prompt·공통 seed 구조를 보존하는 순열로 계산하고 shell 판정 기준을 맞추세요.
- **MAJOR** — `utils_local/physical_aware/b20_rank.py:119`: 설정 지문에 VJS 측정 조건이 없어, 직접 `rank --vjs`를 다른 조건의 폴더로 바꾸면 동일 출력의 상·하위 목록을 덮어씁니다. **수정:** VJS의 `condition.json`·`source.json` 지문을 설정 비교에 포함하세요.
- **MAJOR** — `utils_local/physical_aware/b21_corr.py:206`: 설정 지문에서 평가기 입력·조건과 `require_all`이 빠져, 직접 `corr`의 평가기 입력을 바꿔도 기존 결과를 덮어씁니다. 입력 교체로 ρ가 `1`에서 `−1`로 바뀌어도 성공합니다. **수정:** 평가기 입력 식별자·조건 지문·`require_all`을 재개 검사에 포함하세요.
- **MINOR** — `utils_local/physbench/videophy_eval.py:92`: 전달한 `--batch_size`를 공식 VideoPhy-2 `inference.py`가 사용하지 않아 `B21_VP_BATCH`와 무관하게 한 영상씩 처리합니다. **수정:** 공식 파일은 유지하고 로컬 runner에서 실제 batch 처리를 구현하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)