- `workdir/_tmp/staging_leading_sgv_261127/utils_local/physical_aware/sgv_order.py:342` — **MAJOR**: `--videophy_fp`만 지정하면 지문 검사를 건너뛰고 표를 생성해 다른 영상의 PC 점수를 섞을 수 있다. 수정: `--videophy_fp` 사용 시 `--clips_manifest`를 필수로 요구하거나 지문을 독립적으로 검증한다.
- `shells/others/physical_aware/truncated_vjs_body.sh:88` — **MAJOR**: 생성 DB에서 `TV_GEN_VIDEOPHY_FP`만 지정하면 `CMF`가 비어 있다는 이유로 지문 인자가 조용히 빠진다. 수정: 지문 경로가 주어졌을 때 manifest가 없으면 오류를 내거나 지문을 별도로 검증한다.
- `shells/others/physical_aware/truncated_vjs_body.sh:81` — **MAJOR**: `TV_EXCLUDE_SHORT=1`이어도 전체 목록의 motion을 먼저 계산하므로 1프레임 clip에서 실패해 제외 단계에 도달하지 못한다. 수정: manifest에서 짧은 영상과 해당 짝 장면을 motion 계산 전에 제외한다.
- `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:33` — **MINOR**: 외부에서 지정한 `GPU_LOCK` 경로를 검증하지 않아 `workdir/` 밖에 디렉터리와 잠금 파일을 만들 수 있다. 수정: 정규화한 잠금 경로가 `${ROOT}/workdir/` 아래인지 검사한다.
- `workdir/_tmp/staging_leading_sgv_261127/shells/others/physical_aware/leading_sgv_body.sh:53` — **MINOR**: `LS_DATASETS`가 공백뿐이면 데이터셋을 처리하지 않고도 완료로 판정한다. 수정: 반복문 전에 유효한 데이터셋이 하나 이상인지 검사한다.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 2 MINOR)