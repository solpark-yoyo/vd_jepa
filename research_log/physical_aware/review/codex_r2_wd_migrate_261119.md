- `utils_local/check/migrate_workdir_261119.py:799` — **MAJOR**: `state.json.tmp`가 외부 파일을 가리키는 symlink이면 해당 파일을 잘라 쓰며, `moves.tsv`도 외부 쓰기를 차단하지 않습니다. 수정: 로그·임시 파일 각각의 실제 경로를 검사하고 symlink를 따라가지 않도록 여세요.
- `utils_local/check/migrate_workdir_261119.py:950` — **MAJOR**: 충돌로 이동을 거부한 기존 `list.csv`·`source.json`까지 `fix_records()`가 수정하여 기존 prompt와 다른 영상을 연결하거나 `data_root`를 덮어씁니다. 수정: 이동 완료가 확인된 파일만 후처리하고 충돌 목적지는 제외하세요.
- `utils_local/check/migrate_workdir_261119.py:947` — **MAJOR**: `rec`만 경계 검사하므로 하위 `gen`·`vjs` 또는 별도 eval 경로가 외부 symlink이면 후처리가 `workdir/` 밖 파일을 수정합니다. 수정: 각 수정 대상과 임시 파일의 실제 경로를 쓰기 직전에 검사하세요.
- `utils_local/check/migrate_workdir_261119.py:594` — **MAJOR**: 영상 충돌만 setting을 보류하므로 latent가 충돌해도 영상·목록은 이동하며, 이후 학습이 목적지에 있던 다른 latent를 읽습니다. 수정: latent 등 필수 연관 파일의 충돌도 setting 전체 보류로 전파하세요.
- `utils_local/check/migrate_workdir_261119.py:287` — **MAJOR**: 목록에서 참조하는 symlink 영상을 건너뛰면서 목록은 이동하여 `videos/...` 참조가 끊겨도 종료 코드 0을 반환합니다. 수정: 참조 영상이 이동 불가이면 해당 setting의 results·record·eval을 함께 보류하세요.
- `utils_local/check/migrate_workdir_261119.py:853` — **MINOR**: 같은 초에 재실행하면 동일한 보고서 이름을 `os.replace()`하여 이전 충돌·재평가 기록을 잃습니다. 수정: 고유한 보고서 이름과 배타적 생성을 사용하세요.
- `shells/others/check/migrate_workdir_261119.sh:13` — **MINOR**: `--apply`가 공통 초기화의 `mkdir`까지 활성화하여 HOME·cache·TMPDIR를 `workdir/` 밖에 생성합니다. 수정: 공통 초기화는 디렉터리 생성 없이 실행하고 실제 적용은 Python의 `--apply`로 처리하세요.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 2 MINOR)