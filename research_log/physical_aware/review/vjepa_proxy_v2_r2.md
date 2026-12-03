- `utils_local/physical_aware/vjepa_proxy/table.py:182` — **MAJOR** — 같은 영상에서 여러 차례 proxy를 고르고 각각 보정되지 않은 p값으로 유의를 판정하므로 선택된 결과의 유의성이 과대평가될 수 있습니다. 수정: 전체 시도에 대한 다중 비교를 보정하고, 선택한 proxy를 별도 보류 데이터에서 검증하세요.
- `utils_local/physical_aware/vjepa_proxy/plugins.py:208` — **MAJOR** — `surp_s4_ctx`가 원본 FPS의 v1 `s4f_c8`과 24 FPS로 재표본화한 v2 `s4f_c4/c12`를 결합해 context별 시간 구간이 달라집니다. 수정: 세 설정을 같은 FPS와 window로 추출하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:121` — **MAJOR** — 서로 다른 ID의 basename이 같아도 허용하지만 clip은 basename으로 읽어 두 ID에 같은 영상이 연결될 수 있습니다. 수정: basename 중복을 거부하거나 ID별 clip 경로를 보존하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:222` — **MAJOR** — 재계산이 실패해도 이전 표와 점수 파일이 남아, 이후 `grid` 단독 실행이나 결과 확인 시 오래된 결과를 현재 결과로 오인할 수 있습니다. 수정: 실행 단위 임시 디렉터리에 결과를 완성한 뒤 함께 교체하고 실패 시 이전 결과를 명확히 구분하세요.
- `utils_local/physical_aware/vjepa_proxy/grid.py:164` — **MINOR** — 재개 판단이 clip 크기와 초 단위 수정 시각만 비교하므로 같은 크기의 clip이 같은 초에 바뀌면 오래된 grid를 건너뜁니다. 수정: clip 내용의 해시를 metadata에 저장해 비교하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:195` — **MINOR** — `--n_boot 0`에서 `ci95`가 `None`인데 우월 후보가 있으면 이를 인덱싱해 출력이 실패합니다. 수정: `--n_boot`을 양의 정수로 검증하고 CI 부재도 처리하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:263` — **MINOR** — checkpoint 경로를 현재 작업 디렉터리 기준으로 기록해 다른 디렉터리에서 같은 추출을 재개하면 `condition.json` 비교가 실패합니다. 수정: ROOT 기준 상대경로 또는 정규화된 절대경로를 기록하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 3 MINOR)