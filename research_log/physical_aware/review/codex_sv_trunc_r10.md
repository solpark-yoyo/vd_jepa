- [shells/others/physical_aware/leading_sgv_body.sh:28](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/leading_sgv_body.sh:28) — **MINOR** — `GPU_LOCK`을 검증하지 않아 `workdir/` 밖에 lock 디렉터리와 파일을 만들 수 있으며, 일반 online 설정의 기본값도 `${HOME}/tmp/gpu4090.lock`입니다. 수정: 공용 lock 경로를 `workdir/` 아래로 정하고 정규화한 경로가 그 안에 있는지 검증하세요.

VERDICT: REVISE (0 CRITICAL, 0 MAJOR, 1 MINOR)