# [phyco] Codex 리뷰 대응 (2026-11-29)
라운드: s0_judge_r1·r2, s12_r1·r2, shell_judge_r1·r2, shell_main_r1·r2. CRITICAL 0. 고친 MAJOR 는 각 라운드 다음 판에 반영 (pytest 11 개 통과).
받아들이지 않은 MAJOR (이유):
- "LoRA·resume 을 workdir/ 밖 ckpt/lora_ckpt/ 에 씀": 프로젝트 규칙 (CLAUDE.md "ckpt 경로 규칙", 사용자 지정) 이 학습 LoRA 를 ckpt/lora_ckpt/ours/<바탕>/<loss>/… 에 두라고 함.
- "aug (reverse·freeze·shuffle) 음성 라벨이 틀릴 수 있음": PhyCo-Sim 은 모두 에너지가 줄어드는 낙하·충돌·미끄러짐이고, 움직임 검증 (aug_ok) 을 통과한
  영상만 쓰며, WISA 는 비가역 label 만. 남는 오라벨 가능성은 논문에 한계로 적고, ablation (PJ_SOURCES=vp2 = aug 없음) 으로 영향 확인.
- "DETACH 가 상대 $0 을 다시 실행": 공용 _common.sh 의 동작. shell 은 ROOT 에서 실행 (머리말에 명시).
