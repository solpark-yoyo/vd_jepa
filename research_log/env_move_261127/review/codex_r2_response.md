# env 옮기기 Codex r2 대응
- docker 안에서 ../env 가 안 보임 → 고침: env/load.sh 의 실행 예, env/h100_full/load_and_run.sh, shells/others/check/image_smoke.sh 가 env 를 /workspace/env 에 읽기 전용으로 mount (container 안 ROOT=/workspace/root → env_dir = /workspace/env). DRY_RUN 으로 -v 확인.
