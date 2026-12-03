- **MAJOR — [utils_local/jepa_score/measure.py:479](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/measure.py:479)**: 누락된 배열을 재측정한 worker가 새 점수까지 기록한 후 병합 전에 부모가 죽으면, 재개 시 `stale`이 사라져 새 점수는 버리고 옛 점수와 새 배열을 완료로 처리합니다. 수정: 재측정 세대 정보를 디스크에 유지하고 점수와 배열을 함께 재진입 가능하게 병합하세요.
- **MAJOR — [utils_local/jepa_score/measure.py:93](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_score/measure.py:93)**: 옛 유한 점수의 누락 배열을 재측정할 때 새 점수가 비유한이어도, `read_done`이 옛 점수와 새 배열을 조합해 성공으로 판정합니다. 수정: 같은 측정의 유한 점수와 배열만 완료로 인정하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 0 MINOR)