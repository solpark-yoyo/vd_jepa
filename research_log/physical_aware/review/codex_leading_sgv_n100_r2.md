- `shells/others/physical_aware/leading_sgv_body.sh:16` — **MAJOR**: 결과 폴더 잠금을 잡기 전에 가중치 검사가 실패하면 `die`가 기존 결과 JSON을 덮어쓸 수 있다. 수정: 결과 상태를 쓰는 검사와 오류 처리 전에 잠금을 획득한다.
- `shells/others/physical_aware/leading_sgv_body.sh:34` — **MAJOR**: 다른 설정으로 재실행해 조건 검사가 실패하면 `die`가 기존 완료 결과 JSON을 실패 결과로 덮어쓴다. 수정: 조건 불일치 시 기존 결과를 건드리지 않고 오류만 출력한 뒤 종료한다.
- `shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh:18` — **MINOR**: 불러오는 공통 초기화가 일반 실행 시 `~/.cache`, `~/tmp` 또는 `/tmp/vd_jepa_home_<uid>`를 생성한다. 수정: 캐시와 임시 디렉터리 및 대체 경로를 `workdir/` 아래로 지정한다.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 1 MINOR)