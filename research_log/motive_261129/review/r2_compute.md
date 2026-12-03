- **CRITICAL — `utils_local/motive/mask.py:37`**: 기본 `track0` 변위는 frame 0의 픽셀 좌표에 있지만 각 시점의 latent 위치에 그대로 곱해, 이동한 물체 대신 출발 위치를 가중할 수 있습니다. **수정:** 가시성을 고려해 변위를 해당 프레임 좌표로 warp한 뒤 mask를 만드세요.
- **MAJOR — `utils_local/motive/flow.py:59`**: 기본 `track0`은 첫 프레임부터의 누적 변위이므로, [논문 §2.1](https://arxiv.org/html/2601.08828)의 인접 프레임 간 flow와 다릅니다. 논문 §3.4의 AllTracker 출력 설명은 해석이 모호합니다. **수정:** 인접 프레임 flow를 사용하고 논문의 의도와 결과를 비교 검증하세요.
- **MAJOR — `utils_local/motive/grads.py:55`**: 기본 `t=751`, `σ=0.751`은 고정값이며 scheduler의 실제 denoising trajectory 중간점을 구하지 않습니다. [논문 Appendix F.1](https://arxiv.org/html/2601.08828)은 중간점을 사용합니다. **수정:** 사용 중인 scheduler의 중간 timestep을 계산하거나 이 차이를 실험 설정에 명시하세요.
- **MAJOR — `utils_local/motive/latents.py:68`**: 과거 설정 A에서 skip한 뒤 설정 B로 같은 ID의 latent를 만들고 A를 재개하면, 오래된 A skip을 인정하면서 B의 `.pt`를 남겨 후속 단계가 잘못 사용할 수 있습니다. `flow.py:119`에도 같은 문제가 있습니다. **수정:** 성공 시 skip 기록을 무효화하고, skip을 인정할 때 충돌하는 산출물을 제거하세요.
- **MAJOR — `utils_local/motive/latents.py:91`**: `valid`는 현재 CSV의 영상·caption이나 전처리 설정과 저장된 지문을 대조하지 않아, 같은 ID의 입력이 바뀌어도 이전 latent 또는 skip을 승인합니다. **수정:** 현재 입력과 설정으로 지문을 다시 계산해 latent와 skip 모두 검증하세요.
- **MAJOR — `utils_local/motive/flow.py:136`**: tracker 체크포인트의 앞뒤 일부만 해시하므로 중간 가중치가 바뀌어도 기존 mask를 재사용합니다. `latents.py:116`의 encoder와 `grads.py:203`의 transformer 지문도 일부 해시에 의존합니다. **수정:** 전체 내용 해시 또는 검증된 모델 digest를 사용하세요.
- **MAJOR — `utils_local/motive/grads.py:111`**: latent 설정 지문과 파일 크기만 비교하므로 `.pt` 내용이 같은 크기로 바뀌면 이전 gradient를 재사용합니다. **수정:** 실제 latent 파일의 내용 해시를 저장하고 재개·merge 때 검증하세요.
- **MAJOR — `utils_local/motive/grads.py:257`**: motion mask가 전부 0인 clip은 gradient norm도 0이 되어 작업이 중단되고, 같은 명령으로 재개해도 같은 지점에서 다시 중단됩니다. **수정:** 영 gradient의 제외·기록 정책을 정의하고 후속 선택에도 일관되게 적용하세요.
- **MINOR — `utils_local/motive/flow.py:64`**: `--pair_batch=-1`이면 반복문이 실행되지 않아 모든 flow와 mask가 조용히 0으로 저장됩니다. **수정:** 인자 파싱에서 `pair_batch >= 1`을 강제하세요.

VERDICT: REVISE (1 CRITICAL, 7 MAJOR, 1 MINOR)