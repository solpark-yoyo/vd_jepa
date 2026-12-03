# workdir 새 구조 (사용자 지정 2026-11-19, 코드 적용 전)

상태: 2026-11-19 사용자 확정, code 적용 완료 (옛 결과 이동은 `shells/others/check/migrate_workdir_261119.sh`, 기본은 목록만 출력). 영상 이름 = `v<생성 prompt sha256 앞 12>_s<seed>.mp4`.

## 사용자 요구 (원문 요지)
- `workdir/{online,offline}/exp_main` 아래로 결과를 모은다. 지금처럼 offline shell 이 `workdir/Wan2.1-…-Diffusers/` 에 바로 쓰면 관리가 안 된다.
- 최종 영상은 record 가 아니라 `results/<prompt_name>/` 에 둔다.
- 평가는 `eval/physical_aware/<prompt_name>/<prompt 수>/` (예 10, 344) 에 둔다.
- workdir 경로 하네스는 사용자가 더 지정할 예정.

## 구조 (2026-11-19 사용자 확정)
```
workdir/<online|offline>/<exp_main|exp_smoke>/<ckpt>/<method>/<k=v>/…/seed=<S>/
    results/<prompt_name>/<prompt>_s<seed>.mp4     최종 영상 (여기에만)
    eval/physical_aware/<bench>/<N>/               지표 (N = 344, 10, first10, 590, 160)
    eval/train/                                    loss 곡선
    record/<prompt_name>/<N>/                      생성 log·조건 파일 (영상 없음)
    record/<prompt_name>/generation.txt            seed·해상도·step (다르면 섞지 않고 멈춤)
    record/train/                                  train_log·conf·train_settings
workdir/<mode>/<exp>/<ckpt>/{_tables,_runs,_data}/physical_aware/…
workdir/_analysis/physical_aware/<ID>/             method 가 아닌 분석 실험 (그대로)
```
- `<prompt_name>` = `videophy`, `videophy2`, `phygenbench`. PhysVid 는 method 폴더 `physvid/`.
- SMOKE=1 은 `exp_smoke`.
- `vp10` (34 개마다 1 개) 은 `10`, `vpfirst10` (앞 10 개) 은 `first10` 으로 평가 폴더를 나눈다.

## 적용할 때 할 일
1. `_paths.sh`·`wd_layout.py`·`check_layout` 을 새 구조로.
2. 생성 코드가 영상을 `record/…/gen` 에 두고 복사하는 부분을 없애고 `results/<prompt_name>/` 에 바로 씀.
3. 옛 결과를 옮기는 script (DRY_RUN 목록 먼저, 옮긴 기록, 여러 번 돌려도 안전, 조건 파일 안 옛 경로 수정, 옮긴 뒤 resume 확인).
4. pytest·DRY_RUN·`check_layout`·Codex 2 round.
