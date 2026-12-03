- [utils_local/jepa_reward/gen.py:199](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/gen.py:199) — **MAJOR**: 첫 병렬 실행에서 다른 shard가 `gen_conf.json`과 `list.csv`를 검사 도중 생성하면 신규 폴더를 legacy로 오판해 shard가 종료될 수 있습니다. 수정: 공통 메타데이터 검사와 초기화를 프로세스 간 잠금으로 직렬화하세요.
- [utils_local/jepa_reward/gen.py:225](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/gen.py:225) — **MINOR**: shard 인자를 검증하기 전에 `list.csv` 등을 갱신하므로 잘못된 shard 명령도 기존 목록을 덮어쓸 수 있습니다. 수정: 인자 파싱 직후 `SH.check_shard`를 호출하세요.
- [utils_local/jepa_reward/gen.py:286](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/jepa_reward/gen.py:286) — **MINOR**: 유한하지 않아 저장하지 않은 영상도 진행률에 포함되어 완료 수가 부풀려집니다. 수정: 저장에 성공한 항목 수만 `bar.update`에 전달하세요.

VERDICT: REVISE (0 CRITICAL, 1 MAJOR, 2 MINOR)