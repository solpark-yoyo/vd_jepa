- [utils_local/physical_aware/wmreward_bon.py:277](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/wmreward_bon.py:277) — **MAJOR** — 재개 시 후보 영상의 크기와 앞뒤 1 MiB만 비교하므로, WMReward 측정 후 첫 `cand_list` 실행 전에 영상 중간이 바뀌면 이전 surprise를 새 영상의 점수로 재사용할 수 있습니다. 수정: 영상 전체의 SHA-256으로 점수 재사용 여부를 검증하세요.

- [vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh:8](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phy_aware/vjs/ours/vjs_bon_matches_wmreward_bon_100prompt_fullcfg.sh:8) — **MINOR** — 구축 판정은 세 arm을 요구한다고 명시하지만 기본 실행은 `aprx_top1`을 포함한 네 arm을 모두 평가해야 완료됩니다. 수정: 판정 문구를 실제 기본 조건에 맞게 고치세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 1 MINOR)