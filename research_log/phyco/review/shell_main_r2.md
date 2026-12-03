- [utils_local/phyco/arm_eval.py:101](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/arm_eval.py:101) — **MAJOR**: `scores.jsonl`에서 조건과 영상 지문을 확인하지 않고 ID별 마지막 점수를 사용하므로 judge 설정을 A→B→A로 바꾸면 B의 점수가 표에 들어갈 수 있고, NaN/inf도 전파됩니다. 수정: 현재 `cond`와 `fp`가 일치하는 유한한 점수만 집계하세요.

- [utils_local/phyco/judge_data.py:259](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/judge_data.py:259) — **MAJOR**: 움직임만으로 역재생·정지·섞기가 물리 위반임을 단정해 학습과 평가에 거짓 음성이 들어갈 수 있으며, WISA의 `collision` 역재생도 같은 문제입니다. 수정: 실제 위반 여부가 검증된 변환만 음성으로 사용하세요.

- [shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:48](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:48) — **MAJOR**: judge 지문이 앞 2MB만 반영해 이후 가중치가 바뀌어도 같은 실험 경로를 사용하고 기존 산출물과 충돌할 수 있습니다. 수정: 설정과 전체 adapter 가중치를 해싱하고 읽기 실패 시 중단하세요.

- [shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:50](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:50) — **MAJOR**: 학습 결과와 재개 체크포인트를 `workdir/` 밖의 `ckpt/lora_ckpt/`에 기록합니다. 수정: 학습 산출물 경로를 `workdir/` 아래로 옮기세요.

- [shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:34](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:34) — **MAJOR**: `judge` 단독 실행은 GPU 검증을 건너뛰므로 지정된 GPU 2·3 제한을 위반할 수 있습니다. 수정: GPU가 필요한 단계 목록에 `judge`를 추가하세요.

- [utils_local/phyco/judge_data.py:339](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/judge_data.py:339), [utils_local/phyco/sft_clips.py:102](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/sft_clips.py:102) — **MAJOR**: 두 결과 출력은 `check_out`을 통해 `datasets/`, `ckpt/lora_ckpt/` 및 `PHYCO_EXTRA_OUT` 경로에도 기록할 수 있습니다. 수정: 두 CLI의 결과 출력 경로를 `workdir/` 아래로 제한하세요.

- [utils_local/phyco/arm_eval.py:158](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/utils_local/phyco/arm_eval.py:158) — **MAJOR**: `PHYCO_EXTRA_OUT`이 설정되면 그 값과 관계없이 모든 출력 경로가 허용됩니다. 수정: 예외를 제거하고 출력 경로를 `workdir/` 아래로 제한하세요.

- [shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:122](/mnt/aix25201/parksol/vd_jepa/ori_vd_jepa_0/shells/online/exp_main/phyco/vlm_reward_lora_improves_phys.sh:122) — **MINOR**: 헤더의 `draft gen eval table` 예시는 `judge`를 실행하지 않지만 표 생성은 모든 judge 점수 파일을 요구하므로 새 실행에서 실패합니다. 수정: 예시에 `judge`를 넣거나 judge 점수가 없을 때 선택적으로 생략하세요.

VERDICT: REVISE (0 CRITICAL, 7 MAJOR, 1 MINOR)