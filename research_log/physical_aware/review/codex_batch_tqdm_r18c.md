- **MINOR** — [leading_sgv_body.sh:76](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:76): `stage_gpus.csv`를 기록한 후 `stage_times.csv`에 해당 행이 추가되기 전에 강제 종료되면, 재개 후 CPU 단계 시간이 GPU 시간으로 집계될 수 있습니다. **수정:** GPU 수와 단계 시간을 원자적으로 함께 기록하거나 고유 단계 ID로 결합하세요.

- **MINOR** — [apply.sh:48](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/workdir/_tmp/staging_leading_sgv_261127/apply.sh:48): `--rollback`이 백업 검증 전에 `APPLYING` 마커를 만들기 때문에 검증 실패 시 실제 롤백 없이 마커가 남아 이후 실험 실행을 차단합니다. **수정:** 백업 존재와 해시를 모두 검증한 뒤 마커를 만드세요.

- **MINOR** — [leading_sgv_orders_like_pc_a6000_n100.sh:27](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/leading_sgv_orders_like_pc_a6000_n100.sh:27), [leading_sgv_intphys2_pairs.sh:27](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/leading_sgv_intphys2_pairs.sh:27): `_common.sh`가 불러오는 `_runtime_env.sh`는 실 실행 시 기본적으로 `HOME/.cache`와 `HOME/tmp` 또는 `/tmp`에 디렉터리를 만듭니다. **수정:** 환경 초기화 전에 캐시와 임시 디렉터리를 `workdir/` 아래로 지정하세요.

VERDICT: REVISE (0 CRITICAL, 0 MAJOR, 3 MINOR)