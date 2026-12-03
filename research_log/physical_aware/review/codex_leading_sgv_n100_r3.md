- [shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh:18](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh:18) — **MINOR**: 공통 초기화가 일반 실행 시 `~/.cache`, `~/tmp` 또는 `/tmp/vd_jepa_home_<uid>`를 생성할 수 있다. 수정: 공통 초기화 전에 캐시와 임시 디렉터리를 `workdir/` 아래로 지정한다.

VERDICT: REVISE (0 CRITICAL, 0 MAJOR, 1 MINOR)