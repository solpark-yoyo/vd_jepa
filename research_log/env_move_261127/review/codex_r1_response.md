# env 옮기기 Codex r1 대응
3 개 모두 이번 변경 (env_dir·ROOT 찾기·mv) 과 무관한 기존 동작 → 이번에는 고치지 않음 (open issue 로만):
- env_check.py 가 버전 조건 (>=, <) 을 비교하지 않음
- env/load.sh 의 ddiff load 가 현재 폴더에 .ddiff-image 를 풀 수 있음 (h100_full/load_and_run.sh 는 workdir/_tmp 임시 폴더를 씀)
- env/build.sh 가 TAG 의 '/' 를 파일 이름에서 바꾸지 않음
