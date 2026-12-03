- **MAJOR** — [diff_bswarn.patch:38](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/batch_infer_261127/diff_bswarn.patch:38): `gen --num_gpus > 1`의 부모는 기록하지 않고 worker는 `num_gpus=1`로 기록하므로 GPU 수가 틀리며, `batch_size` 변경 경고도 worker 로그에만 남습니다. **수정:** 부모가 실제 GPU 수로 기록·경고하고 worker 중복 기록을 구분하세요.

- **MAJOR** — [diff_bswarn.patch:228](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/batch_infer_261127/diff_bswarn.patch:228): VideoPhy는 다른 shard의 기록을 비교하지 않아 직접 실행한 shard 점수를 다른 `batch_size`로 병합할 때 경고하지 않습니다. 수동 병합에서는 shard 기록도 부모로 옮기지 않습니다. **수정:** 모든 관련 shard 기록을 병합 전에 비교하고 부모 기록에 보존하세요.

- **MAJOR** — [diff_bswarn.patch:229](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/batch_infer_261127/diff_bswarn.patch:229): VideoPhy shard의 최신 실행보다 오래된 부모 기록을 항상 뒤에 놓기 때문에, 부모가 `batch_size=1`, 이후 shard가 `2`로 실행된 뒤 `1`로 재개하면 경고가 누락됩니다. **수정:** 실행 시각을 기록하고 전체 기록에서 실제 최신 실행을 선택하세요.

- **MAJOR** — [diff_bswarn.patch:161](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/batch_infer_261127/diff_bswarn.patch:161): 전체 영상의 해시 계산이 `decode_s` 타이머 안에 들어가므로 `decode_s`와 `total_s`에 해싱 시간이 섞여 기존 실행과의 시간 비교가 왜곡됩니다. **수정:** 해시 계산을 decode 타이머 밖으로 옮기거나 별도 시간 항목으로 기록하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 0 MINOR)