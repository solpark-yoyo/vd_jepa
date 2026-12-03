- [arm_eval.py:80](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/arm_eval.py:80) — **MAJOR**: 누락·비유한 점수를 버리고 VideoPhy 영상의 교집합만 분석하며, 필수 VideoPhy-2 파일이 없어도 성공해 불완전한 결과로 판정할 수 있습니다. **수정:** 예상 영상 집합과 두 평가 파일의 모든 점수를 검증하고 불일치 시 중단하세요.

- [sft_clips.py:52](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/sft_clips.py:52) — **MAJOR**: SFT는 전체 train 영상으로 물성 경계를 계산하지만 judge 데이터는 영상 수 상한을 적용한 표본으로 계산해 같은 값의 고저 분류가 달라질 수 있습니다. **수정:** 양쪽에서 동일한 train 집합과 경계 함수를 사용하세요.

- [vlm_reward_lora_improves_phys.sh:73](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:73) — **MAJOR**: `sft` 단계만 재실행하면 중단된 `sft_lat`의 부분 manifest나 이전 clip 목록을 검증 없이 학습할 수 있습니다. **수정:** 학습 전에 현재 clip 목록과 latent 처리 완료 상태를 검증하세요.

- [vlm_reward_lora_improves_phys.sh:102](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:102) — **MAJOR**: 헤더가 명시한 reward hacking 점검에 필요한 arm별 judge 점수를 평가하지 않아 VideoPhy-2 변화와 비교할 수 없습니다. **수정:** 동일 평가 영상의 judge 점수를 측정해 base 대비 변화와 함께 기록하세요.

- [vlm_reward_lora_improves_phys.sh:113](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:113) — **MAJOR**: 표 경로에 학습 설정과 `PC_SEED`가 없어 다른 실험의 `table.json`과 `table.md`를 덮어씁니다. **수정:** 표 경로에 모든 비교 대상의 학습 설정과 seed를 포함하세요.

- [vlm_reward_lora_improves_phys.sh:47](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:47) — **MAJOR**: 학습 결과인 LoRA와 `resume.pt`를 지정된 결과 폴더인 `workdir/` 밖의 `ckpt/lora_ckpt/`에 씁니다. **수정:** 결과 체크포인트를 `workdir/` 아래에 저장하세요.

- [vlm_reward_lora_improves_phys.sh:97](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:97) — **MAJOR**: `EVAL_SET=vpfirst<N>`의 N이 전체 prompt 수보다 커도 실제로는 전체만 평가하면서 요청한 N을 결과 경로에 표시합니다. **수정:** 생성 전에 N이 사용 가능한 prompt 수 이하인지 확인하세요.

- [vlm_reward_lora_improves_phys.sh:46](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:46) — **MINOR**: `DR_HP`에 `PC_DR_PROMPTS`, judge의 전체 식별자와 draft-only의 rank가 없어 서로 다른 설정이 같은 출력 경로를 공유하고 재실행이 충돌합니다. **수정:** 누락된 설정과 judge 지문을 경로에 포함하세요.

- [arm_eval.py:131](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/arm_eval.py:131) — **MINOR**: 출력 경로 검사가 `datasets/`와 `ckpt/lora_ckpt/`도 허용해 표와 captions를 `workdir/` 밖에 쓸 수 있습니다. **수정:** 이 명령의 결과 경로를 `workdir/` 아래로 제한하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 2 MINOR)