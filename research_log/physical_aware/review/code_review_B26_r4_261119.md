- **MAJOR** — [utils_local/physical_aware/b26_lowvram.py:272](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b26_lowvram.py:272): B7에 `source.json`이 없으면 경로만 비교하여, 같은 경로의 checkpoint가 교체되어도 이전 정확 score와 비교합니다. 현재 B7에서도 변경된 지문으로 검증 통과를 재현했습니다. **수정:** B7 측정 당시의 검증 가능한 checkpoint 해시를 필수로 대조하고, 없으면 비교를 중단하세요.

- **MAJOR** — [utils_local/physical_aware/b26_lowvram.py:174](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b26_lowvram.py:174): score·timing을 영상별로 직접 append하여, batch 4에서 첫 영상 저장 후 중단하면 재개 시 나머지가 batch 3으로 기록됩니다. 모두 완료 처리되지만 비용 비교에는 1개만 남아 중단 시점에 따라 판정 표본이 달라집니다. **수정:** 원래 배치 구성을 유지하고 배치의 score·timing을 함께 `tmp → rename`으로 커밋하세요.

- **MINOR** — [utils_local/physical_aware/b26_lowvram.py:221](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b26_lowvram.py:221): `--device cpu`는 `peak_vram_mib=0`을 기록하지만 완료 판정은 양수만 허용하므로, 같은 명령을 재실행하면 완료된 영상도 전부 다시 계산합니다. **수정:** CPU 실행을 명시적으로 거부하거나 CPU의 완료 판정에서는 VRAM 0을 허용하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)