- **MAJOR** — [utils_local/common/video_out.py:14](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/common/video_out.py:14): `prompts_fp`를 비교에서 제외하지만 PhysVid에서는 실제 생성 입력인 `pos`·`neg`도 이 지문에 포함되어, 조건이 다른 영상을 재사용합니다. **수정:** 공유 영상별 실제 생성 조건 지문을 비교하세요.

- **MAJOR** — [utils_local/common/video_out.py:65](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/common/video_out.py:65): 다른 실행의 `gen_conf.json`이 없으면 검사를 통과해, 출처가 불명확한 기존 영상을 현재 조건의 결과로 채택합니다. **수정:** 재사용 대상 영상의 생성 조건을 확인할 수 없으면 중단하세요.

- **MAJOR** — [utils_local/check/migrate_workdir_261119.py:819](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/check/migrate_workdir_261119.py:819): 목적지 상위 디렉터리의 symlink를 검사하지 않아, `results`가 외부를 가리키면 원본 영상을 `workdir/` 밖으로 이동하고 정상 종료합니다. **수정:** 모든 쓰기·이동 목적지의 실제 경로가 허용된 `workdir` 내부인지 검증하세요.

- **MAJOR** — [utils_local/check/migrate_workdir_261119.py:286](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/check/migrate_workdir_261119.py:286): 영상과 `list.csv`는 해시 ID로 바꾸지만 `gen/latents/p00_s42.pt`는 그대로여서, 영상 ID로 latent를 찾는 학습·분석 코드가 실패합니다. **수정:** 대응하는 latent 파일명과 참조도 동일한 ID 매핑으로 변경하세요.

- **MAJOR** — [utils_local/check/migrate_workdir_261119.py:858](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/check/migrate_workdir_261119.py:858): 충돌·prompt 불명으로 영상은 원래 위치에 남겨도 `list.csv`는 이동하므로, 그대로 둔 `videos/p00_s42.mp4` 상대 경로가 끊어집니다. **수정:** 건너뛴 영상의 참조를 CSV의 새 위치 기준으로 다시 계산하거나 관련 기록도 함께 남기세요.

- **MAJOR** — [utils_local/check/migrate_workdir_261119.py:567](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/check/migrate_workdir_261119.py:567): VideoPhy-2 CSV는 헤더와 index 열이 있고 영상 경로는 `row[1]`인데, 항상 `row[0]`을 검사해 정상 점수도 재평가 대상으로 격리합니다. **수정:** 헤더를 제외하고 bench별 영상 경로 열을 사용하세요.

- **MAJOR** — [shells/others/check/migrate_workdir_261119.sh:13](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/check/migrate_workdir_261119.sh:13): 기본 DRY_RUN도 `_common.sh` → `_runtime_env.sh`를 통해 HOME·cache·TMPDIR에 `mkdir`을 실행하여 헤더의 무쓰기 약속을 위반합니다. **수정:** 이 래퍼에서는 디렉터리를 생성하지 않는 초기화 경로를 사용하세요.

- **MAJOR** — [shells/_paths.sh:46](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/_paths.sh:46): `WD_EXP`를 검증하지 않아 `WD_EXP=../../research_log`이면 결과 경로가 `research_log/` 아래로 빠져나갑니다. **수정:** `WD_EXP`를 허용된 실험 이름으로 검증한 뒤 경로를 조립하세요.

VERDICT: REVISE (0 CRITICAL, 8 MAJOR, 0 MINOR)