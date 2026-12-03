- **MAJOR** — [vjepa_proxy_prereg_261129.md:11](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/vjepa_proxy_prereg_261129.md:11): 사전등록은 두 proxy에 Holm 보정을 요구하지만, 후속 표 생성기는 보정하지 않은 `p < 0.05`로 성공을 판정합니다. 수정: 사전등록된 검정군에 Holm step-down을 적용한 결과로 판정하세요.

- **MAJOR** — [vjepa_proxy_prereg_261129.md:11](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/research_log/physical_aware/vjepa_proxy_prereg_261129.md:11): 순열 p는 proxy와 PC의 상관이 0인지 검정하므로, 관측된 ρ가 WMReward보다 크더라도 우월성의 통계적 근거가 되지 않습니다. 수정: 보류 결과를 보기 전에 짝을 고려한 `Δρ` 우월성 검정과 다중비교 규칙을 명시하거나 결론을 관측값 비교로 한정하세요.

- **MAJOR** — [sgv_order.py:266](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/sgv_order.py:266): `read_scores`는 마지막 측정이 실패해도 이전 유한 점수를 유지하고 파일을 이름순으로 읽어 `table`과 `svcheck`가 재개 규칙과 다른 값을 사용할 수 있습니다. 수정: `_svt.measure_last_rows`로 충돌을 검사하고 영상별 마지막 행이 유한할 때만 인정하세요.

- **MINOR** — [vjepa_proxy_holdout_db100.sh:38](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_add/vjepa_proxy_pc/vjepa_proxy_holdout_db100.sh:38): 공통 초기화는 `HOME`이나 cache 경로를 사용할 수 없으면 `/tmp/vd_jepa_home_<uid>`를 생성할 수 있습니다. 수정: 대체 경로도 `workdir/` 안으로 제한하고 사용할 수 없으면 중단하세요.

- **MINOR** — [proxy_pc_spearman_body.sh:15](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:15): `DETACH=1`에서 상속된 `PID_FILE`을 공통 코드가 그대로 사용하므로 PID 기록을 `workdir/` 밖에 쓸 수 있습니다. 수정: `PID_FILE`을 `workdir/` 아래로 고정하거나 실제 경로를 검증하세요.

- **MINOR** — [proxy_pc_spearman_body.sh:195](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/proxy_pc_spearman_body.sh:195): WMReward shard 병합 전에 중단한 뒤 `PS_NUM_GPUS`를 바꾸면 이전 shard에서 완료한 영상도 다시 측정합니다. 수정: 이전 shard의 조건과 영상 지문을 확인한 뒤 완료 점수를 재사용하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 3 MINOR)