- **MAJOR** — [shells/online/physical_aware/run_B18.sh.new_layout:193](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B18.sh.new_layout:193): RW 점수가 바뀌면 기존 split CSV·JSON을 덮어쓴 뒤 205행에서 불일치로 중단하여, 기존 실험의 split 기록이 훼손됩니다. **수정:** 임시 경로에 생성하고 저장된 split hash와 비교한 뒤 반영하세요.

- **MINOR** — [shells/online/physical_aware/run_B18.sh.new_layout:282](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B18.sh.new_layout:282): 긴 `EXT_S`의 here-string은 `DRY_RUN`에서도 임시파일을 생성하려 하며, 현재 읽기 전용 환경에서는 실패를 무시해 외부 비교 행이 모두 빠진 채 성공 종료합니다. **수정:** 임시파일 없는 문자열 분리를 사용하고 파싱 실패 시 중단하세요.

- **MINOR** — [research_log/physical_aware/patches_261118/APPLY.md:18](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/patches_261118/APPLY.md:18): 5단계의 실제 실행은 캐시가 불완전하면 학습·생성·평가를 재개하므로, 6단계의 “GPU 실행 전 리뷰”보다 먼저 GPU 작업이 시작될 수 있습니다. **수정:** 리뷰를 실제 실행 앞으로 옮기고 재개 여부를 읽기 전용 검사로 먼저 확인하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 2 MINOR)