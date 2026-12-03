- **MAJOR** — [topk_vjs_and_wmreward_track_pc_db100.sh:25](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh:25): `NUM_GPUS=2`를 `PS_NUM_GPUS`의 대체값으로 사용하면서 자식 프로세스에도 상속해, `measure`와 `videophy_eval`이 자체 다중 GPU 실행과 셸의 shard 실행을 동시에 요청받아 실패한다. 수정: `PS_NUM_GPUS`를 정한 뒤 `NUM_GPUS`를 해제하거나 자식에 `NUM_GPUS=1`을 전달한다.

- **MAJOR** — [proxy_pc_spearman_body.sh:104](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:104): 공개 DB 선행 실행에 `PS_N`, `PS_T`, `PS_FPS`를 전달하지 않아 기본 설정으로 장시간 측정한 뒤에야 조건 불일치로 중단될 수 있다. 수정: 대응하는 `LS_N`, `LS_T`, `LS_FPS`를 전달하고 기존 결과의 조건을 실행 전에 확인한다.

- **MAJOR** — [proxy_pc_spearman_body.sh:102](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:102): `PS_DBS=openvid` 또는 `intphys2`만 요청해도 선행 셸은 기본적으로 두 DB를 모두 처리하므로, 불필요한 수 시간의 계산이나 다른 DB의 오류가 요청한 실행을 막을 수 있다. 수정: 기존 결과 조건을 확인하면서 필요한 공개 DB만 준비하도록 선행 실행을 구성한다.

- **MAJOR** — [topk_vjs_and_wmreward_track_pc_db100.sh:30](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjs_phy/topk_vjs_and_wmreward_track_pc_db100.sh:30): `TMPDIR` 설정 전에 불리는 `_runtime_env.sh`가 기본적으로 `HOME/.cache`, `HOME/tmp` 등을 생성하며, `PS_TMPDIR`과 `GPU_LOCK` 계열 경로도 `workdir/` 밖을 허용한다. 수정: 공통 초기화 전에 캐시·임시 경로를 `workdir/` 아래로 정하고 모든 쓰기 경로를 검증한다.

- **MINOR** — [proxy_pc_spearman_body.sh:91](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:91): 다중 GPU shard 단계를 GPU 시간 기록 없이 실행하므로 결과의 `gpu_hours_stage`가 실제 사용량보다 작다. 수정: shard별 GPU 점유 시간을 합산해 기록한다.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)