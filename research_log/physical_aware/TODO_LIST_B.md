# TODO list — 주제 B. Physical-Aware 에서 생각 (world model)

출처: Notion `261105 Meeting / 2. TODO list` (2026-11-14 06:42 UTC 판), 2026-11-16 에 읽어 옮김. 이 폴더의 shell 은 `shells/others/exp_main/physical_aware/run_<TODO>.sh`.

> 상위 질문 (N09): reward model 설계 — physical plausibility 를 VideoJEPA quantity 로 설계할 수 있을까?

| TODO | 태그 | 목적 | 실험할 것 | 판정 기준 | 선행 | 우선 | shell |
|---|---|---|---|---|---|---|---|
| B1 | 실험 구축 | JEPA Score 와 physical plausibility 를 비교할 data 와 측정 도구를 마련 | 물리 타당 / 위반 video 집합 (IntPhys 2), video 별 JEPA-SCORE (JEPA-OpenVid code) | 두 집합 모두 video 별 score 가 나옴 | 없음 | P0 | `full_vjs_measurable_intphys.sh` |
| B2 | 검증 실험 | JEPA Score 가 물리적 타당성을 반영하는 양인지 확인 | B1 의 두 집합 사이 JEPA-SCORE 분포 비교 | 예 = 두 집합의 score 가 일관되게 다름 / 아니오 = 구분되지 않음 | B1 | P0 | `full_vjs_separates_phys.sh` |
| B3 | 아이디어 설계 | JEPA quantity 를 fine-tuning 신호로 쓸 수 있는지, 안 되면 원리적·실용적 한계인지 | LoRA reward 연결 설계, fine-tuning 후 plausibility 비교, 실패 원인 기록 | 예 = fine-tuning 후 plausibility 개선 / 아니오 = 개선 없음과 그 원인 | B2 | P1 | `vjs_reward_lora_improves_phys.sh` (구현 없음, exit 4) |
| B4 | 아이디어 설계 | 단일 score 가 약할 때 contrastive 가 더 나은 신호인지 | B1 집합으로 +/− 쌍, B3 단일 score reward 와 비교 | 예 = contrastive 의 개선 폭이 더 큼 / 아니오 = 차이 없음 | B3 | P1 | `contrastive_vjs_beats_single_vjs.sh` (구현 없음, exit 4) |

원문 조각: N10 "VideoJEPA 를 이용해서 … lora로 잘 태울 수 있는지?(practical하게) ⇒ 정말 안 되는지, 그냥 안 되는지.", N11 "어떤 video 가 말이 되는지? ⇒ VJEPA로 JEPA Score",
N12a "JS가 physical-aware와 비슷한가?", N12b "아니면, JEPA 같다가 physics를 설명할 수 있는가?", N12c "JEPA의 quantity를 LoRA 태울 수 있을까?", N12d "contrastive (physical: + , 아닌거: -)".

실행 순서: B1 → B2 → B3 → B4. 태그 뜻: 실험 구축 = code·pipeline·data 만들기, 검증 실험 = 가설을 결과로 확인, 아이디어 설계 = 새 reward·적용 방식 설계.

같은 폴더의 다른 실험 (TODO 목록 밖): `shells/others/exp_main/jepa_openvid/` (JEPA-OpenVid major·minor, M0–M3), `shells/others/exp_main/imagenet64/` (ImageNet64 JEPA_SCORE, 11-06).
