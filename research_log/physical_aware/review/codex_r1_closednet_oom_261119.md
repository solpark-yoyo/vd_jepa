- `utils_local/jepa_reward/jepa_grad.py:132` — **MAJOR**: 정규화하지 않은 `JTu(Y)`로 유한차분하여 작은 Jacobian에서는 fp32 perturbation이 0으로 소실됩니다(재현 score: 정확값 −16.12, 기본 `q=1` −19.74). **수정:** `Jv`의 방향을 정규화하고 결과에 norm을 복원하세요(`:78`도 동일).
- `utils_local/jepa_reward/wan.py:122`, `utils_local/physical_aware/b18_train.py:138` — **MAJOR**: 앞뒤 일부만 해시하는 `file_fp`와 크기·mtime만 확인하는 `path_id`가 가중치 변경을 놓쳐 이전 체크포인트·clean feature를 잘못 재사용합니다. **수정:** 실제 모델 파일 전체의 SHA-256을 재개·캐시 식별자에 포함하세요.
- `utils_local/physical_aware/b18_train.py:202`, `:208` — **MINOR**: `clean_feats/`·`clean_feats.pt`를 LoRA용 `--out`에 저장하여 현재 호출부에서는 `workdir/` 밖인 `ckpt/lora_ckpt/`에 계산 결과가 생성됩니다. **수정:** feature 캐시 경로를 `workdir/` 하위로 분리하세요.
- `utils_local/check/tests/lora_train/test_closed_network_fixes.py:72` — **MINOR**: `HOME="/"`로 실행한 환경 보정이 pytest 임시 폴더 밖의 `/tmp/vd_jepa_home_<uid>`와 `.cache`를 생성하고 남깁니다. **수정:** fallback 경로를 테스트용 임시 폴더로 주입하고 정리하세요.

파일 수정 없이 CPU 테스트 4개와 메모리 내 재현을 확인했습니다. 전체 pytest는 실행하지 않았습니다.

VERDICT: REVISE (0 CRITICAL, 2 MAJOR, 2 MINOR)