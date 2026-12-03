- **MAJOR** — [utils_local/physical_aware/b11_pairs.py:293](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b11_pairs.py:293): 같은 영상을 공유하는 짝들을 독립으로 가정한 이항 검정이 최종 판정을 결정합니다. 실제 반례에서 이항 `p=0.0198`, 정확 순열 `p=0.0532`인데도 ‘예’입니다. **수정:** prompt 내 순열 검정을 판정에 사용하고 두 셸 헤더도 함께 변경하세요.

- **MAJOR** — [utils_local/physbench/videophy_eval.py:92](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/videophy_eval.py:92): VideoPhy-2는 남은 영상 전체를 처리한 뒤 저장하므로, 중단 시 해당 호출에서 완료한 영상도 전부 재평가합니다. B11의 영상 단위 재개 설명과 다릅니다. **수정:** 영상별 결과를 즉시 저장하고 재개 시 완료 항목을 제외하세요.

- **MINOR** — [shells/common/physical_aware/_todo.sh:35](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/_todo.sh:35): 실행 디렉터리를 `ROOT`로 바꾼 뒤 상대 경로 `$0`를 재실행하여, 스크립트 폴더에서 `DETACH=1 bash ./run_B11.sh`를 실행하면 자식 프로세스가 실패합니다. **수정:** `cd` 전에 실행 파일의 절대 경로를 확보하세요.

- **MINOR** — [shells/online/physical_aware/_cfg.sh:16](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/_cfg.sh:16): `DRY_RUN=1`에서도 `mkdir -p`를 실행하여 `${HOME}/tmp` 등 폴더 밖 디렉터리를 생성할 수 있습니다. **수정:** 디렉터리 생성을 dry-run에서 생략하고 임시 경로를 `workdir/` 아래로 지정하세요.

- **MINOR** — [shells/common/physical_aware/B11.sh:40](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B11.sh:40): `PYE`·`PYC`가 캐시 경로를 제한하지 않아 소스 아래 `__pycache__`와 홈의 Matplotlib 캐시가 생성됩니다. **수정:** `PYTHONDONTWRITEBYTECODE=1`과 `workdir/` 아래 `MPLCONFIGDIR`를 모든 Python 호출에 적용하세요.

- **MINOR** — [shells/common/physical_aware/B11.sh:52](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/common/physical_aware/B11.sh:52): online 기본 `GPU_LOCK`으로 `${HOME}/tmp/gpu4090.lock`을 생성하여 지정된 저장 영역을 벗어납니다. **수정:** lock을 공유하는 스크립트들의 경로를 동일한 허용 `workdir/` 위치로 통일하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 4 MINOR)