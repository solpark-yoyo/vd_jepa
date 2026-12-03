- `utils_local/physical_aware/truncated_vjs.py:670` — **MAJOR**: `scene`이 있으면 모든 장면에 Possible·Impossible 짝을 요구하므로 기본 실험의 `one_per_scene` IntPhys2 입력이 분석을 완료하지 못합니다. 수정: 단일 영상 장면은 cluster로 허용하고, 짝 검증과 비교 B는 짝 분석에만 적용하세요.
- `utils_local/physical_aware/truncated_vjs.py:379` — **MAJOR**: `perm_delta`는 두 점수의 교환 가능성을 검정하지만, 주장의 귀무가설인 두 Spearman 상관의 동등성은 교환 가능성을 보장하지 않아 유의수준이 잘못될 수 있습니다. 수정: 상관 차이에 적합한 cluster를 고려한 검정으로 바꾸세요.
- `utils_local/physical_aware/truncated_vjs.py:418` — **MAJOR**: 짝을 순서대로 통째로 섞어 Possible끼리, Impossible끼리만 PC를 재배치하므로 전체 영상의 ρ > 0 검정이 아닙니다. 예를 들어 모든 짝의 점수와 PC가 각각 `[1, 0]`이면 ρ는 1이지만 순열 p값은 1입니다. 수정: 짝 내부 의존성과 검정할 전체 상관을 모두 반영하는 검정을 사용하세요.
- `utils_local/physical_aware/sgv_order.py:236` — **MAJOR**: 기존 `clips.json`에 `out_sha`가 없으면 손상되거나 교체된 클립의 현재 해시를 그대로 신뢰해 재개하므로 잘못된 영상으로 PC를 평가할 수 있습니다. 수정: 해시가 없는 기존 클립은 원본에서 다시 인코딩하고 새 해시를 기록하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 0 MINOR)