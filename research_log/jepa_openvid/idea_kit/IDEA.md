# JEPA-OpenVid — V-JEPA 2 JEPA-SCORE 로 OpenVid-1M real video 의 major·minor 구분

- **출처**: 2026-11-05 meeting (노션 VD 하단, V-JEPA reward 질문) 과 2026-11-13 의 지시. `/idea-discovery` 를 거치지 않았다. 그래서 ranking, novelty check, reviewer 점수 절은 없다.
- **Rank label**: USER_REQUEST (연구자가 직접 정한 실험)

## 1. 지시 (2026-11-13, 원문)

> 그러면 openvid-1m를 VJEPA로 JEPA-SCORE를 계산해서, major와 minor를 구분하고 싶어. backprop을 안 걸 예정이야 torch.no_grad를 하면 된다. openvid-1m 를 일부분 random sampling해서 그 db를 VJEPA-score를 계산해서 뭐가 major인지 minor인지. VJEPA의 quantity로 physical plausible한 quantity를 만들 수 있을까? 라는 의문에 대한 실험을 너가 vd안에서 진행하자!!

> 그리고 한 video당 측정하는 시간 및 pick vram을 기록하는 csv를 생성하자

## 2. Idea

- **질문**: V-JEPA 의 quantity 로 physically plausible 한 quantity (video reward 의 재료) 를 만들 수 있는가.
- **Method (실제로 하는 일)**:
  1. OpenVid-1M 에서 seed 0 무작위 표본 clip 을 뽑는다 (순서가 고정이라 앞 N 개가 크기 N 의 무작위 표본이다).
  2. Frozen V-JEPA 2 ViT-L (vjepa2-vitl-fpc64-256) 로 clip 마다 JEPA-SCORE 를 잰다. f = patch token 평균 (K = 1,024), J = ∂f/∂x, score = Σ_k log max(σ_k(J), 1e-6). 학습은 없고 parameter 는 고정이며, autograd 는 입력에 대한 Jacobian 을 구하는 데만 쓴다 (score 의 값만 잰다).
  3. score 순으로 major (상위) 와 minor (하위) 를 가르고, 그 순서가 재현되는지 (window, T, 수치 조건), pixel 통계로 설명되는지, 같은 clip 의 시간 구조 (reverse, shuffle, freeze; 대조 hflip) 를 깨면 낮아지는지를 본다.
  4. video 마다 걸린 시간과 peak VRAM 을 csv 로 남긴다 (`timing.csv`, 모음 `results/timing_all.csv`).
- **Hypothesis**: JEPA-SCORE 는 real video 에 재현 가능한 major / minor 순서를 주고 (C1), 시간 구조에 민감하다 (C2). Anti-claim: 입력 복잡도·움직임 양·frame 겉모습만 따른다.
- **Minimum experiment**: `refine-logs/EXPERIMENT_PLAN.md` 의 M1–M3 (n = 1,000, 그 앞 200 clip 의 변형 4 개와 window·T 비교). GPU 시간은 M0 가 잰 clip 당 시간으로 정한다.
- **오프라인 준비 메모**:
  - **ckpt**: `ParkSol/ori_vd_jepa` (`ckpt/original_ckpt/vjepa2-vitl-fpc64-256/{config.json, model.safetensors, video_preprocessor_config.json}`)
  - **반입 데이터**: OpenVid-1M 표본 clip 과 목록 (`$PS_DATA_ROOT/openvid_jepa_sample/`)
  - **환경**: target 서버는 하네스 기본 H100 (python 3.10, torch 2.9.0) 이고 완성 image 가 없어서 base 위에 run image 를 만든다 (BUILD, `ps/stage_a.sh` 3.5–3.6). B300 이면 완성 image t35-v41 을 그대로 쓴다. encoder 와 전처리는 순수 torch 로 옮겼다 (`utils_local/jepa_score/vjepa2_torch.py`; t35-v41 의 transformers 4.49 에 `VJEPA2Model` 이 없다).
  - **자리**: 하네스 `runs/run_20261114_jepa/ideas/idea_01` (2026-11-14 연구자 결정: run_20261113 과 따로 새 run).
