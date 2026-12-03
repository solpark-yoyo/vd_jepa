- **MAJOR** — `utils_local/physical_aware/b21_corr.py:113`: 생성 시 같은 seed의 noise를 여러 prompt에서 재사용하지만, 순열은 prompt마다 독립적으로 수행해 prompt 간 의존성을 깨뜨립니다. 의존성을 재현한 예에서 현재 p값은 0.002, seed 공동 순열의 정확 p값은 0.333이었습니다. **수정:** seed를 블록으로 삼아 모든 prompt에 같은 순열을 적용하세요.

- **MAJOR** — `shells/others/physical_aware/B20.sh:32`: `measure.py`는 영상 내용의 지문 없이 파일명과 기존 유한 점수만으로 완료를 판단합니다. 같은 경로의 MP4가 교체·재생성되면 이전 영상의 VJS로 순위를 만들고 새 영상의 PC·WMReward와 비교할 수 있습니다. **수정:** 영상별 내용 hash를 VJS와 함께 기록하고, 재개 시 달라졌으면 중단하세요.

- **MAJOR** — `utils_local/physical_aware/b20_rank.py:71`, `utils_local/physical_aware/b21_corr.py:186`: Python 진입점에는 기존 출력의 설정 검증이 없습니다. 직접 호출하면 같은 `out_dir`에 다른 `k`, `vjs_sign`, 입력 또는 분석 설정으로 덮어쓰며, `k=1 → 2` 재호출도 모두 성공했습니다. **수정:** Python에서도 입력·설정 지문을 비교하고 불일치하면 쓰기 전에 중단하세요.

- **MAJOR** — `shells/others/physical_aware/B20.sh:47`, `shells/others/physical_aware/B21.sh:62`: 호출되는 `finish()`는 판정 JSON을, `videophy_eval.summarize()`는 최종 JSON·CSV를 직접 덮어씁니다. 중단 시 기존 정상 결과가 잘릴 수 있어 `tmp → rename` 요구를 충족하지 않습니다. **수정:** 최종 파일을 임시 경로에 완전히 기록한 뒤 원자적으로 교체하세요.

- **MINOR** — `utils_local/physical_aware/b21_corr.py:210`: `n_perm <= 0`을 허용하며, 순열 검정을 수행하지 않아 p값이 `None`이어도 유효 prompt 수가 충분하면 `"아니오"`로 판정합니다. **수정:** `n_perm >= 1`, `min_prompts >= 1`을 검증하고 검정 미실시는 `"판단 불가"`로 처리하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)