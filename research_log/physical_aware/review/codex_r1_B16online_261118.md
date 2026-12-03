- [shells/online/physical_aware/run_B16.sh:229](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:229) — **MAJOR**: `vrepa_table`이 마지막 `=`로 인자를 분리하므로 `…/seed=0`을 경로 `0`으로 읽어 표 생성이 실패합니다. **수정:** 첫 `=`에서만 분리하도록 호출 규약을 맞추십시오.

- [shells/online/physical_aware/run_B16.sh:147](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:147) — **MAJOR**: B15의 VideoPhy CSV 존재만 확인하므로 5개 평가 후 중단된 결과나 VideoPhy-2가 누락된 결과도 재사용합니다. **수정:** 두 평가 CSV 모두 기대한 10개 영상·caption과 정확히 일치하고 점수가 유효한지 검사하십시오.

- [shells/online/physical_aware/run_B16.sh:134](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:134) — **MAJOR**: B15 평가기 비교가 경로 문자열뿐이어서 같은 경로의 가중치가 교체되면 서로 다른 평가기의 점수가 섞입니다. **수정:** B15의 저장된 `videophy*_fingerprint.json`과 현재 평가기 지문을 비교하십시오.

- [utils_local/physbench/b16_online.py:100](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physbench/b16_online.py:100) — **MAJOR**: 제외한 `lora_scale`을 다시 검증하지 않아 공개 LoRA의 적용 강도가 달라도 `reuse ok`가 됩니다. **수정:** `lora_sha256`과 함께 공개 LoRA의 기대 scale `0.5`도 검사하십시오.

- [shells/online/physical_aware/run_B16.sh:159](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:159) — **MAJOR**: 서로 다른 `RW_BETA/RW_SIGN/RW_GROUP` 실행이 같은 `weights_score.csv`를 lock 없이 덮어써, 다른 실행이 기록한 설정과 실제 학습 가중치가 달라질 수 있습니다. **수정:** 설정별 불변 가중치 경로를 만들고 생성부터 학습 인계까지 동시 실행을 보호하십시오.

- [shells/online/physical_aware/run_B16.sh:114](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:114) — **MAJOR**: GPU 유휴 검사 후 `flock`을 기다리므로 그동안 다른 작업이 GPU를 사용해도 lock 획득 직후 재검사 없이 시작합니다. **수정:** `flock` 획득 후 유휴 조건을 검사하고 실행까지 lock을 유지하십시오.

- [shells/online/physical_aware/run_B16.sh:110](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:110) — **MAJOR**: 기본 `30`회 검사는 첫 검사가 즉시 수행되어 `29×60=1740`초 만에 통과하므로 연속 30분 조건을 위반합니다. **수정:** 기본 검사를 31회로 늘리거나 실제 유휴 경과시간 1800초를 확인하십시오.

- [shells/online/physical_aware/run_B16.sh:94](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:94) — **MAJOR**: `gpu()`가 background subshell에서 실행되어 `WAITED=1`이 부모에 남지 않으며, 완료된 단계를 재확인할 때도 전체 대기를 반복합니다. **수정:** `WAITED`를 부모 셸에서 관리하고 실제 외부 명령만 background로 실행하십시오.

- [shells/online/physical_aware/run_B16.sh:38](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:38) — **MAJOR**: `DRY_RUN=1`에서도 `mkdir`를 실행해 조건에 따라 `~/tmp`를 생성합니다. 기존 테스트는 결과 폴더만 확인해 이를 놓칩니다. **수정:** 디렉터리 생성을 DRY_RUN 분기 뒤로 옮기고 임시 경로의 쓰기도 검증하십시오.

- [shells/online/physical_aware/run_B16.sh:110](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/run_B16.sh:110) — **MINOR**: `gpu_guard` 호출에는 bytecode 쓰기 방지가 없어 소스 폴더의 `__pycache__`에 파일을 생성할 수 있습니다. **수정:** 이 호출에도 `PYTHONDONTWRITEBYTECODE=1`을 적용하십시오.

VERDICT: REVISE (0 CRITICAL, 9 MAJOR, 1 MINOR)