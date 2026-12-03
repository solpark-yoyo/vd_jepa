- **MAJOR — `utils_local/physical_aware/truncated_vjs.py:753`**: 재개 설정에 `wm_clips_dir`의 경로만 포함되어 영상 내용이 바뀌어도 이전 WMReward 결과를 재사용할 수 있습니다. 수정: 대상 영상의 현재 지문을 `conf`에 포함하거나 건너뛰기 전에 재검증하세요.
- **MAJOR — `workdir/_tmp/staging_leading_sgv_261127/apply.sh:60`**: 백업 복사 중 중단되면 잘린 `before/` 파일을 재실행과 rollback이 정상 백업으로 취급합니다. 수정: 임시 파일에 백업하고 `BASE.sha256`을 검증한 뒤 원자적으로 교체하며 rollback 전에도 검증하세요.
- **MINOR — `workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:410`**: 제외 전 목록으로 장면 중복을 검사해 `--exclude_short` 적용 후 독립 표본이 된 경우에도 p값을 비웁니다. 수정: 최종 `vids`에 남은 영상만 검사하세요.
- **MINOR — `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:33`**: 기본 online 설정의 `GPU_LOCK`이 `${HOME}/tmp/gpu4090.lock`이어서 `workdir/` 밖에 lock 파일을 만듭니다. 수정: lock 경로를 `workdir/` 아래로 지정하고 검증하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 2 MINOR)