- `utils_local/check/gen_batch_probe.py:94` — **MAJOR**: 판정에 C를 사용하지 않아 서로 다른 prompt를 넣은 batch에서 첫 step부터 큰 차이가 나도 “버그 아님, 수치 차이의 증폭”이라고 표시할 수 있다. 수정: C의 첫 step과 이후 궤적을 검증하고, R·A·B만으로 버그 없음을 단정하지 않는다.
- `utils_local/check/gen_batch_probe.py:81` — **MAJOR**: C는 scheduler 적용 후 latent 기준 상대 오차인데 B는 transformer 출력 기준 상대 오차여서 헤더처럼 두 값을 직접 비교할 수 없다. 수정: B의 두 출력에 동일한 첫 scheduler step을 적용해 C와 같은 latent 기준 지표를 구한다.
- `utils_local/check/gen_batch_probe.py:83` — **MAJOR**: B는 공통 embedding을 복제하지만 A·C는 batch별로 prompt를 다시 인코딩하므로 text encoder의 batch 차이가 C에 섞여 원인을 분리할 수 없다. 수정: A·C에 공통 embedding 대조군을 추가하거나 batch별 cond·uncond embedding을 직접 비교한다.
- `utils_local/check/gen_batch_probe.py:94` — **MAJOR**: B의 CFG 결합 오차만 판정하므로 cond와 uncond의 큰 차이가 결합 과정에서 상쇄되어 헤더의 B 조건을 통과할 수 있다. 수정: cond, uncond, CFG의 상대 오차를 각각 판정한다.
- `utils_local/check/gen_batch_probe.py:91` — **MAJOR**: `--guidance <= 1`에서도 B는 CFG를 계산하지만 WanPipeline은 CFG를 끄므로 B와 R·A·C가 서로 다른 계산을 측정한다. 수정: 해당 입력을 거부하거나 B에도 pipeline과 같은 CFG 분기를 적용한다.

VERDICT: REVISE (0 CRITICAL, 5 MAJOR, 0 MINOR)