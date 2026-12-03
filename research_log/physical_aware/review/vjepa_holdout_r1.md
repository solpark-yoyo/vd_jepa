- [shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:9](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:9) — **MAJOR**: 안내된 후속 명령은 `VP_PROXIES=all`을 기본 사용하므로 고정한 단일 proxy 대신 모든 proxy를 holdout에서 평가합니다. 수정: dev에서 선정한 proxy를 사전 기록하고 `VP_PROXIES`로 명시하세요.

- [shells/others/physical_aware/proxy_pc_spearman_body.sh:215](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:215) — **MAJOR**: 완료 판정이 IntPhys 2까지 요구하므로, IntPhys 2를 금지한 holdout 실험은 두 DB를 모두 구축해도 `부분`으로 기록됩니다. 수정: 진입 shell이 요구하는 DB 집합으로 완료 여부를 판정하세요.

- [utils_local/physical_aware/sgv_order.py:266](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/sgv_order.py:266) — **MAJOR**: `read_scores`는 실패한 최신 행을 무시하고 파일명순으로 유한한 점수를 선택해 오래된 성공값을 사용할 수 있으며, `read_frames_used`도 실패 행을 무시합니다. 수정: score와 frames를 동일한 최신 행에서 읽고 실패 또는 충돌을 미완료로 처리하세요.

- [shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:37](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:37) — **MINOR**: 공통 초기화는 `HOME`이 없거나 쓸 수 없으면 `/tmp/vd_jepa_home_<uid>`를 만들어 `workdir/` 밖에 씁니다. 수정: 공통 초기화 전에 `workdir/` 내부의 사용 가능한 `HOME`을 지정하세요.

- [shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:52](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:52) — **MINOR**: 상대 `PS_OV_EXCLUDE`는 작업 디렉터리 변경 전에 검사하고 변경 후 다시 열어 다른 파일을 읽거나 실패할 수 있습니다. 수정: 검사 전에 절대 경로로 변환하세요.

- [shells/others/physical_aware/proxy_pc_spearman_body.sh:91](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:91) — **MINOR**: 다중 GPU shard를 `stage`의 CPU 작업으로 기록해 `gpu_hours_stage`에서 실제 GPU 사용 시간 대부분이 빠집니다. 수정: shard별 GPU lock 보유 시간을 합산해 기록하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 3 MINOR)