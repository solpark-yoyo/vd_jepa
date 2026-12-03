- [utils_local/physical_aware/proxy_pc_spearman.py:149](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/proxy_pc_spearman.py:149) — **MAJOR**: 같은 `scene`의 영상이 여러 개여도 독립 표본으로 p값과 유의성을 계산해 통계적 판정을 왜곡할 수 있음. 수정: `scene` 중복을 거부하거나 장면 단위 통계 검정을 사용한다.

- [utils_local/physical_aware/proxy_pc_spearman.py:164](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/proxy_pc_spearman.py:164) — **MAJOR**: 서로 다른 영상 ID가 같은 `sv_file` 경로로 변환될 수 있으며, Full VJS 합까지 같으면 검사도 통과해 Top-k 값이 섞임. 수정: 목록에서 변환된 SV 경로의 중복을 검사한다.

- [utils_local/physical_aware/proxy_pc_spearman.py:125](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/proxy_pc_spearman.py:125) — **MAJOR**: 같은 영상의 최신 `surprise`가 비유한 값이면 이전 유한 값을 그대로 사용해 오래된 점수로 표를 만들 수 있음. 수정: 마지막 기록을 기준으로 유효성을 검사하고 비유한 값이면 해당 영상을 누락 처리한다.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 0 MINOR)