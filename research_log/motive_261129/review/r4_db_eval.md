- [db_eval.py:241](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_eval.py:241) — **MAJOR** — VideoPhy-2 SA는 길이 제한에 들어가는 caption도 첫 문장만 평가하므로 FT에 쓰인 전체 caption의 동작·의미가 빠져 arm 간 비교가 왜곡될 수 있다. **수정:** 전체 caption이 제한에 들어가면 그대로 사용하고, 초과할 때만 축약하며 축약 비율을 보고한다.
- [db_eval_videophy.sh:85](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/data_curation/db_eval_videophy.sh:85) — **MAJOR** — VideoPhy-2는 각 task의 모든 영상을 처리한 뒤에야 결과를 저장하므로 중단 후 재개하면 해당 task에서 이미 처리한 영상도 반복한다. **수정:** 전용 wrapper에서 고정된 작은 묶음마다 결과를 원자적으로 저장하고 완료된 묶음을 건너뛴다.
- [db_eval.py:251](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/db_eval.py:251) — **MAJOR** — 기존 caption 순서에 새 항목을 덧붙여 같은 최종 arm 집합도 실행 이력에 따라 VideoPhy batch 구성이 달라지고, `VP_BATCH` 변경도 기록 지문에 반영되지 않아 서로 다른 구성의 점수가 섞일 수 있다. **수정:** 평가 항목의 batch 구성을 결정적으로 고정하고 batch 크기와 구성을 지문에 포함해 변경 시 재평가한다.

지정된 두 파일은 MOTIVE의 gradient·mask·influence 식을 구현하지 않으므로, 이 파일들에서 논문 식과의 불일치는 확인할 수 없었다.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 0 MINOR)