- [shells/others/physical_aware/leading_sgv_body.sh:43](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/leading_sgv_body.sh:43) — **MAJOR** — VJS는 중앙의 8/16프레임을 보지만 VideoPhy PC는 영상 전체에서 32프레임을 뽑으므로, 순위 차이에 관측 구간 차이가 섞입니다. **수정:** 두 평가의 시간 범위를 맞추거나 구간 차이의 영향을 별도로 검증하세요.

- [shells/others/physical_aware/leading_sgv_body.sh:22](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/others/physical_aware/leading_sgv_body.sh:22) — **MAJOR** — 재개 조건에 영상 내용 지문이 없어 VJS 측정 후 같은 경로의 영상이 바뀌면 이전 VJS와 새 영상의 PC를 결합할 수 있습니다. **수정:** 영상별 내용 해시를 저장하고 각 평가와 재개 전에 확인하세요.

- [utils_local/physical_aware/sgv_order.py:146](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/utils_local/physical_aware/sgv_order.py:146) — **MINOR** — 입력 검증 실패 시 이전 표가 남아 실패한 재실행의 결과로 오인될 수 있습니다. **수정:** 실패 시 기존 표를 무효화하거나 실행 조건별 결과 디렉터리를 사용하세요.

- [shells/online/physical_aware/_cfg.sh:23](/home/geonsoo/Desktop/Datasets/Parksol/vd_jepa/ori_vd_jepa_0/shells/online/physical_aware/_cfg.sh:23) — **MINOR** — 기본 `GPU_LOCK`이 `${HOME}/tmp`에 있어 GPU 단계의 `flock`이 지정된 작업 폴더 밖에 잠금 파일을 쓸 수 있습니다. **수정:** 공유 작업들이 동일한 `workdir/` 내부 잠금 경로를 사용하도록 설정하세요.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 2 MINOR)