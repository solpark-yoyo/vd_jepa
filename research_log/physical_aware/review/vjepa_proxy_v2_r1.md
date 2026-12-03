- `utils_local/physical_aware/vjepa_proxy/table.py:182` — **MAJOR** — 셸 헤더는 ρ가 WMReward보다 크면 찾는 대상으로 정의하지만, 코드는 proxy 자체의 상관 유의성까지 요구해 해당 후보를 누락합니다. **수정:** 판정 조건을 헤더와 일치시키고 상관 유의성과 Δρ 검정을 별도로 표시하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:114` — **MAJOR** — 고정 프레임 간격을 공통 시간 간격으로 해석하지만 실제 OpenVid clip의 fps가 서로 달라 proxy의 시간척도와 window 수가 달라집니다. **수정:** 공통 fps로 재표본화하거나 타임스탬프 기준으로 window를 만들고 설정을 기록하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:147` — **MAJOR** — `d1` window는 원본 프레임마다 이동한다고 설명하지만 `::4`로 추출한 열에서 이동하므로 실제로는 원본 4프레임마다 이동합니다. **수정:** 원본 프레임 기준 시작점을 생성해 빠진 세 위상을 포함하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:116` — **MAJOR** — 기본 `strict=0`에서 일부 영상의 원자료가 없으면 해당 proxy 전체를 제외하고도 정상 종료해, 평가하지 않은 후보에 대해 우위 proxy가 없다는 결과를 낼 수 있습니다. **수정:** 요청한 proxy가 불완전하면 기본적으로 실패하고 부분 결과는 명시적으로만 허용하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:78` — **MAJOR** — `raw_ok`가 메타데이터만 확인하므로 배열이 누락되거나 손상된 NPZ도 완료로 판단해 재개 시 건너뜁니다. **수정:** 필수 배열의 존재·shape·유한성과 파일 무결성을 검증하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:75` — **MAJOR** — `.replace(".npy", ".npz")`가 영상 이름 내부까지 바꿔 `a.npy.mp4`와 `a.npz.mp4`가 같은 출력 파일에 저장될 수 있습니다. **수정:** 마지막 접미사만 교체하고 최종 출력 경로의 중복을 검사하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:221` — **MAJOR** — 재계산이 실패하면 이전 표와 점수 파일이 그대로 남아 현재 실행의 결과로 오인될 수 있습니다. **수정:** 실행 단위로 결과를 준비한 뒤 성공 시 함께 교체하고 실패한 실행의 오래된 결과를 구분하세요.
- `utils_local/physical_aware/vjepa_proxy/extract.py:307` — **MAJOR** — 직접 실행 시 `--out`의 마지막 폴더명만 검사하므로 `workdir/` 밖에 원자료와 로그를 쓸 수 있습니다. **수정:** 실제 출력 경로가 `ROOT/workdir/` 아래인지 검증하세요.
- `utils_local/physical_aware/vjepa_proxy/table.py:214` — **MAJOR** — 직접 실행 시 `--exp`를 검증하지 않아 `workdir/` 밖에 결과 표와 점수를 쓸 수 있습니다. **수정:** 실제 경로가 `ROOT/workdir/` 아래인지 검증하세요.
- `utils_local/physical_aware/vjepa_proxy/plugins.py:159` — **MINOR** — 인접 특징 차이가 0이면 정의되지 않은 각도를 `π/2`로 계산해 정지 구간을 굴곡으로 오인합니다. **수정:** 영벡터가 포함된 쌍을 제외하고 유효한 쌍이 없는 경우를 명시적으로 처리하세요.
- `shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_beats_wmreward.sh:22` — **MINOR** — ROOT 밖에서 상대 경로로 실행하고 `DETACH=1`을 쓰면 `cd` 이후 자식이 원래 상대 경로의 스크립트를 찾지 못할 수 있습니다. **수정:** `cd` 전에 스크립트의 절대 경로를 보존해 detach에 사용하세요.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 2 MINOR)