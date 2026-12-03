- **MAJOR** — [shells/others/physical_aware/_b20_frame.sh:26](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_b20_frame.sh:26): 재개 조건에 `B20_TOPK`·`B20_VJS_SIGN`이 없어 값을 바꿔도 기존 순위를 덮어쓰며 B21도 이를 허용합니다. **수정:** 순위 설정과 입력 지문을 저장하고 B20 재개 및 B21 실행 전에 일치를 검증하세요.

- **MAJOR** — [utils_local/physical_aware/b21_corr.py:125](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b21_corr.py:125): B20에서 `vjs_sign=-1`을 쓰면 top/bottom은 뒤집히지만 B21의 상관은 원래 VJS 방향으로 계산되어 판정 지표끼리 방향이 달라집니다. **수정:** B21에서 `vjs_sign=1`을 강제 검증하거나 저장된 방향을 상관·판정에도 일관되게 적용하세요.

- **MAJOR** — [shells/others/physical_aware/_stage.sh:10](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/_stage.sh:10): 부모 shell에 `SIGTERM`을 보내도 자식 작업이 완료될 때까지 계속 실행되며, 자식만 중단되어 반환한 130/143은 `실패`로 기록됩니다. **수정:** 신호를 실행 중인 자식 프로세스 그룹에 전달하고 종료 코드 130/143도 `중단`으로 처리하세요.

- **MAJOR** — [shells/others/physical_aware/B21.sh:44](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B21.sh:44): 기본 활성화된 VideoPhy-2는 공식 `inference.py`가 전체 목록을 평가한 뒤 저장하므로 중단하면 이미 평가한 영상도 재실행됩니다. **수정:** 공식 코드를 호출하는 어댑터에서 영상 또는 작은 batch 단위로 결과를 확정하고 완료 단위를 건너뛰세요.

- **MAJOR** — [shells/online/physical_aware/run_B21.sh:26](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B21.sh:26): `B21_JUDGE=1` 환경변수를 그대로 허용하여 online에서도 본 실험 판정을 생성할 수 있습니다. **수정:** 공통 몸통에서 `MODE=online`이면 반드시 `--judge 0`을 사용하도록 제한하세요.

- **MINOR** — [shells/others/physical_aware/B20.sh:45](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B20.sh:45), [shells/others/physical_aware/B21.sh:41](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/B21.sh:41): 호출되는 `finish`의 판정 JSON과 `videophy_eval`의 집계 JSON/CSV는 최종 파일에 직접 기록되어 중단 시 불완전한 파일이 노출됩니다. **수정:** 해당 출력도 임시 파일에 완성한 뒤 rename으로 확정하는 래퍼를 사용하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 1 MINOR)