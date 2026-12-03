- **MAJOR** — `utils_local/jepa_reward/jepa_grad.py:156`: [공식 Wan decoder](https://github.com/huggingface/diffusers/blob/v0.35.2/src/diffusers/models/autoencoders/autoencoder_kl_wan.py)의 출력 clamp를 생략하여 포화 pixel에도 gradient가 흐릅니다(합성 예제: 정답 `0`, 반환 `0.5`). **수정:** 재계산한 `out`에 `clamp(-1, 1)`을 적용한 뒤 VJP를 계산하세요.
- **MAJOR** — `utils_local/jepa_reward/jepa_grad.py:135`: `frame_idx`를 dict로 바꾸면서 반복 frame의 마지막 gradient만 남깁니다. 짧은 영상 패딩에서 학습 gradient가 축소됩니다(`[0,0]` 예제: 정답 `1`, 반환 `0.5`). **수정:** 동일 frame index의 `gpix`를 합산하세요.
- **MAJOR** — `utils_local/jepa_reward/jepa_grad.py:10`: CUDA가 없으면 Math SDPA 설정을 건너뛰어 CPU `rsvd_topk_grad`가 Flash Attention의 미지원 2차 미분 오류로 중단됩니다(PyTorch 2.5.1에서 재현). **수정:** CUDA 가용성과 무관하게 gradient 계산 구간에서 Math SDPA를 강제하세요.
- **MINOR** — `utils_local/jepa_score/vjepa2_torch.py:440`: 원본 frame hash가 달라도 전처리 입력·embedding이 같으면 CLI가 `OK`, 종료 코드 `0`을 반환합니다. **수정:** `frames_equal`도 `near`와 최종 성공 조건에 포함하세요.
- **MINOR** — `utils_local/jepa_score/vjepa2_torch.py:338`, `:426`: `--json_out`과 `--ref_out` 경로를 그대로 사용하여 `workdir/` 밖에도 결과를 생성·덮어쓸 수 있습니다. **수정:** 두 출력의 실제 경로가 ROOT의 `workdir/` 아래인지 검증하세요.

VERDICT: REVISE (0 CRITICAL, 3 MAJOR, 2 MINOR)