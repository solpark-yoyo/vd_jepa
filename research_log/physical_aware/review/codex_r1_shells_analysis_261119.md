- **MAJOR** — `utils_local/physical_aware/b12_table.py:35`: `--verdict_ref`를 생략해 실제 판정은 `vjs_dpo − videorepa`인데 머리말·최종 요약은 `vjs_dpo − base`입니다. **수정:** `--verdict_ref base --verdict_arms vjs_dpo`를 명시하십시오.
- **MAJOR** — `shells/others/physical_aware/B11.sh:103`: 같은 영상을 공유하는 모든 짝을 독립 표본으로 이항 검정해 유의성을 과대평가합니다. **수정:** 이미 계산하는 prompt 내부 순열 검정의 p값을 판정에 사용하십시오.
- **MAJOR** — `shells/others/physical_aware/B12.sh:215`: `DATA`가 기존 `datasets/...` 캐시이면 `aux_data`가 그곳의 `manifest.json`을 이번 `B12_CLIPS` 목록으로 덮어써 다른 실험의 입력까지 변경합니다. **수정:** 기존 캐시는 읽기만 하고 변경 산출물은 `workdir/`의 실험별 캐시에 저장하십시오.
- **MAJOR** — `utils_local/common/video_out.py:65`: peer의 `gen_conf.json`이 없으면 검증을 통과시켜, 생성 조건을 확인하지 못한 공유 영상을 완료 항목으로 재사용합니다. **수정:** 이름이 겹치는 기존 영상의 생성 조건이 없으면 재사용을 거부하십시오.
- **MAJOR** — `shells/others/physical_aware/B11.sh:37`: 설정 불일치에서 `die → finish`가 기존 `eval/B11.json`을 `실패`로 덮어써 정상 판정과 B12 선행 조건을 훼손합니다. **수정:** 설정 불일치는 결과 파일을 쓰지 않고 종료하십시오.
- **MINOR** — `shells/others/physical_aware/B12.sh:233`: `plot_loss --log "${LD}"`는 `--copy_to`와 별개로 `ckpt/...`에 `loss_curve.{png,json}`을 먼저 기록합니다. **수정:** `workdir/`에 복사한 로그를 입력으로 사용하고 곡선도 그 안에 직접 저장하십시오.
- **MINOR** — `shells/others/physical_aware/B11.sh:42`: Python 실행에 bytecode 저장 억제가 없어 `utils_local/**/__pycache__`에 파일을 생성합니다. **수정:** `PYTHONDONTWRITEBYTECODE=1`을 export하십시오.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 2 MINOR)