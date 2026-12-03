- [utils_local/physical_aware/b24_bon.py:172](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b24_bon.py:172) — **MAJOR**: WMReward 점수는 영상의 앞뒤만 해시하므로, 첫 점수 측정 중 중단된 뒤 영상 중간이 바뀌면 재개 시 이전 점수를 사용할 수 있습니다. 수정: WMReward 점수 저장·재개·선택에서 영상 전체 SHA-256을 비교하세요.

- [utils_local/jepa_score/measure.py:350](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/measure.py:350) — **MAJOR**: 같은 ID의 영상 내용이 바뀌어도 기존 점수를 완료로 취급합니다. B24 경로에는 별도 가드가 있지만 단독 사용은 보호되지 않습니다. 수정: 영상별 내용 해시를 점수와 함께 기록하고 변경된 영상은 재측정하세요.

- [utils_local/jepa_score/measure.py:350](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/measure.py:350) — **MAJOR**: `--save_sv 0`으로 측정한 뒤 `--save_sv 1`로 재개해도 완료된 ID를 건너뛰어 누락된 `sv`가 복구되지 않습니다. 수정: 요청된 `sv`·`emb` 파일의 존재와 유효성도 완료 조건에 포함하세요.

- [utils_local/jepa_score/measure.py:325](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/measure.py:325) — **MAJOR**: 서로 다른 `num_shards` 구성은 별도 lock을 사용하므로 동시 실행 시 같은 영상을 중복 측정하고 `sv`·`emb`를 덮어쓸 수 있습니다. 수정: 출력 폴더의 shard 구성을 고정하고 충돌하는 실행을 차단하세요.

- [utils_local/physical_aware/b24_bon.py:81](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/b24_bon.py:81) — **MAJOR**: 특이값의 합계·최대·최소·clipped 개수만으로는 해당 점수의 `sv`인지 식별할 수 없어, 다른 스펙트럼이 검사를 통과하면 잘못된 top-k 후보를 고를 수 있습니다. 수정: 점수 기록에 해당 `sv` 전체의 해시를 저장하고 선택 시 비교하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 0 MINOR)