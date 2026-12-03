# Physical-Aware: JEPA Score 를 physical plausibility reward 로

## Milestones
| milestone | TODO | shell (혼자 실행) | 판정 기준 | 조건 |
|---|---|---|---|---|
| M0 | B1 `실험 구축` 물리 타당·위반 video 집합 + JEPA-SCORE pipeline | `shells/run_B1.sh` | 두 집합 모두 video 별 score 가 나옴 | - |
| M1 | B2 `검증 실험` JEPA Score ↔ physical plausibility | `shells/run_B2.sh` | 두 집합의 score 가 일관되게 다름 | - |
| M2 | B3 `아이디어 설계` JEPA quantity 를 LoRA reward 로 | `shells/run_B3.sh` | fine-tuning 후 physical plausibility 개선 | M1 예일 때만 |
| M3 | B4 `아이디어 설계` contrastive reward | `shells/run_B4.sh` | contrastive 의 개선 폭이 더 큼 | M2 다음 |

## TODO (원문)
## 주제 B. Physical-Aware 에서 생각 (world model)

> 상위 질문 (N09): reward model 설계 — physical plausibility 를 VideoJEPA quantity 로 설계할 수 있을까?

### B1. `실험 구축` 물리 타당·위반 video 집합과 JEPA-SCORE 측정 pipeline
- **목적**: JEPA Score 와 physical plausibility 를 비교할 data 와 측정 도구를 마련하고자 한다.
- **실험할 것**:
  - 물리적으로 타당한 video / 위반 video 집합 구성 [확인 필요: data 출처]
  - video 별 JEPA-SCORE 측정 (기존 JEPA-OpenVid code, 서버 `vd_jepa` 활용)
- **판정 기준**: 두 집합 모두 video 별 score 가 나옴
- **원문**: N11 "어떤 video 가 말이 되는지? ⇒ VJEPA로 JEPA Score"
- **선행**: 없음 · **우선순위**: P0

### B2. `검증 실험` JEPA Score 가 physical plausibility 와 대응하는가
- **목적**: JEPA Score 가 물리적 타당성을 반영하는 양인지 확인하고자 한다.
- **실험할 것**: B1 의 두 집합 사이 JEPA-SCORE 분포 비교
- **판정 기준**: 예 = 두 집합의 score 가 일관되게 다름 / 아니오 = 구분되지 않음
- **원문**: N12a "JS가 physical-aware와 비슷한가?", N12b "아니면, JEPA 같다가 physics를 설명할 수 있는가?"
- **선행**: B1 · **우선순위**: P0

### B3. `아이디어 설계` JEPA quantity 를 LoRA reward 로 쓰기 (practical)
- **목적**: JEPA quantity 를 실제 fine-tuning 신호로 쓸 수 있는지, 안 된다면 원리적 한계인지 실용적 한계인지 가리고자 한다.
- **실험할 것**:
  - JEPA quantity 를 LoRA reward 로 연결하는 방식 설계
  - fine-tuning 후 physical plausibility 비교
  - 실패 시 원인 기록 (원리적 / 실용적)
- **판정 기준**: 예 = fine-tuning 후 physical plausibility 개선 / 아니오 = 개선 없음과 그 원인
- **원문**: N10 "VideoJEPA 를 이용해서 … lora로 잘 태울 수 있는지?(practical하게) ⇒ 정말 안 되는지, 그냥 안 되는지.", N12c "JEPA의 quantity를 LoRA 태울 수 있을까?"
- **선행**: B2 · **우선순위**: P1
- 참고: V-JEPA reward 선행 연구 서베이 (261105)

### B4. `아이디어 설계` contrastive (physical +, 위반 −) reward
- **목적**: 단일 score 가 약할 때 contrastive 형식이 더 나은 학습 신호를 주는지 확인하고자 한다.
- **실험할 것**:
  - B1 집합으로 positive·negative 쌍 구성
  - B3 의 단일 score reward 와 비교
- **판정 기준**: 예 = contrastive reward 의 개선 폭이 더 큼 / 아니오 = 차이 없음
- **원문**: N12d "contrastive (physical: + , 아닌거: -)"
- **선행**: B3 · **우선순위**: P1


## 이미 있는 code·ckpt
- code: 서버 `vd/ori_vd_0/utils_local/jepa_score` (v1.4, JEPA-OpenVid thread 판).
- 참조만 (고치지 않음): JEPA-OpenVid idea 폴더 `aris_ps_v0/runs/run_20261114_jepa/ideas/idea_01` (OpenVid 1,000 clip major/minor 실험, 그쪽 B1–B4 는 이 문서의 B 번호와 뜻이 다름).
- ckpt: V-JEPA 2 `vjepa2-vitl-fpc64-256` (HF `ParkSol/ori_vd_jepa` 의 `ckpt/original_ckpt/`).
- 물리 타당·위반 video 집합: 없음. 후보 = real clip 의 시간 변형 짝 (JEPA-OpenVid 의 시간 변형 code 로 바로 가능), IntPhys 2 · InfLevel-lab (받기는 사용자 허락), Wan2.2 real 대 gen.

## 열린 질문
- B1 data = **IntPhys 2** (사용자 결정 2026-11-14 06:27Z). HF `facebook/IntPhys2` 1.82 GB (Main 1,012 · Debug 60 · HeldOut 344 video), CC BY-NC 4.0 "평가 목적만, 생성 AI 응용 금지" → B1·B2 (평가) 에만 쓰고 B3·B4 (LoRA 학습) 에는 쓰지 않음 [사용자 확인 필요]. 반입 대상 `DATA_MISSING`.

## Details
- Source: meetings/261105/TODO_LIST.md, lines 58–97 (상위 질문, B1–B4)
- meeting 261105, 만든 시각 2026-11-14T06:25Z, skill `/ps-todo-to-flow`
