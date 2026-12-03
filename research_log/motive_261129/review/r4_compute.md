- [utils_local/motive/flow.py:88](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/flow.py:88) — **MAJOR** — 기본 `pair`는 인접 프레임 쌍마다 별도 추론하므로, 전체 영상의 AllTracker 출력에서 변위를 취하는 [논문 Eq. 12](https://arxiv.org/html/2601.08828) 및 설계 메모의 `track0`과 다른 mask와 순위를 만듭니다. **수정:** 논문 재현 설정에 `track0`을 사용하고 `pair`는 별도 변형으로 보고하세요. 단, 논문의 인접 프레임 flow 설명과 전체 출력 식 사이에는 해석상 모호함이 있습니다.

- [utils_local/motive/grads.py:62](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/grads.py:62) — **MAJOR** — 기본 `t=751`은 [논문 Appendix F.1](https://arxiv.org/html/2601.08828)의 denoising trajectory 중간점과 다르며, 제공된 Wan scheduler의 50-step 중간값은 약 `833`입니다. **수정:** 논문 재현 실행의 기본값과 shell 설정을 `mid`로 바꾸세요.

- [utils_local/motive/grads.py:179](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/grads.py:179) — **MAJOR** — latent와 mask의 shape만 비교하므로 같은 `id`에 다른 원본 영상이나 fps로 만든 mask를 결합해도 gradient가 정상 결과로 저장·재사용됩니다. **수정:** 두 산출물에 공통 원본·프레임 전처리 지문을 저장하고 계산 전에 일치 여부를 검사하세요.

- [utils_local/motive/latents.py:120](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/latents.py:120) — **MAJOR** — `--out`을 검증하지 않아 결과를 `workdir/` 밖에 생성하거나 덮어쓸 수 있으며, `latents valid`, `flow`, `grads`, `grads merge`에도 같은 문제가 있습니다. **수정:** 각 출력 경로를 쓰기 전에 실경로 기준 `ROOT/workdir` 하위로 제한하고 symlink 탈출도 차단하세요.

- [utils_local/motive/latents.py:151](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/motive/latents.py:151) — **MINOR** — `--batch_size`는 읽기만 묶고 VAE·T5 인코더는 clip마다 호출하므로 모든 단계에서 batch를 사용한다는 프로젝트 규칙을 충족하지 않습니다. **수정:** clip과 caption을 묶어 인코딩하고 결과를 `id`별로 저장하세요.

VERDICT: REVISE (0 CRITICAL, 4 MAJOR, 1 MINOR)