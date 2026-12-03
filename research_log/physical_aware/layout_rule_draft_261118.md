# 하네스 규칙 초안 (2026-11-18, 적용 전)

owner 가 직접 적용한다. 자세한 설명은 `research_log/physical_aware/LAYOUT_261118.md`.

## A. `~/.claude/CLAUDE.md` 의 "실험 code·shell 전역 규칙" 4 번을 아래로 바꿈

4. **생성 path 규칙 (결과 폴더 구조)** (사용자 지정, 2026-11-18): 결과는 바탕 모델 → method → 설정 순으로 둔다.
   ```
   workdir/<ckpt>/<method>/<k=v>/…/seed=<S>/
       results/<eval setting>/<prompt>_s<seed>.mp4
       eval/<topic>/<bench>/<eval setting>/      지표: 표 csv·json, 검정 결과, 평가 지표 원값
       eval/train/                               loss 곡선
       record/<eval setting>/                    latents, embeddings, 생성 log, 점수 원값·지문, 조건 파일
       record/train/                             train_log, conf, train_settings (LoRA 폴더·code 판 지문)
   workdir/<ckpt>/_tables/<topic>/<bench>/<eval setting>/<ID>[/<tag>]/   method 사이 비교 표
   workdir/<ckpt>/_runs/<topic>/<ID>/{eval/<ID>.json, record/log/<ID>.log}   판정·실행 log
   workdir/<ckpt>/_data/<topic>/<kind>/<이름>/                            학습 data 캐시
   workdir/_analysis/<topic>/<ID>/{eval,results,record}/                  method 가 아닌 분석 실험
   ```
   - `<ckpt>` = `ckpt/original_ckpt/ours/` 의 폴더 이름. 학습 없는 method (baseline 등) 는 설정 폴더 없이 바로 eval·results·record.
   - 설정 폴더는 hyper-parameter 하나에 폴더 하나 (`k=v`). 순서 고정: 공통 key (res, clips, steps, lr, rank) → method key → seed 마지막. 값은 넘긴 그대로 (1e-4, 0.5). key 목록·순서는 프로젝트의 경로 helper 머리말에 적는다.
   - code 판 지문 (hash) 은 폴더 이름에 넣지 않고 record 의 조건 파일에 둔다. 같은 폴더에 다른 조건을 섞지 않고 멈춘다.
   - `<eval setting>` = prompt 묶음·seed·생성 해상도 (예 `vp10_seed42_256x448x17`).
   - 폴더 조립은 프로젝트의 경로 helper 한 곳 (shell `shells/others/_paths.sh`, python 은 같은 규칙의 모듈) 에 모으고, shell·python 에 경로를 직접 적지 않는다. 같은 조건이면 같은 폴더 (resume).
   - 학습 가중치 (LoRA safetensors·resume.pt) 는 workdir 이 아니라 ckpt 에 둔다 (5 번). workdir 설정 폴더와의 대응은 `record/train/train_settings.txt` 의 `lora_dir`.
   - 옛 구조의 결과는 지우지 않고 옮기는 script 로 옮긴다 (DRY_RUN 으로 목록 먼저, 옮긴 기록 남김, 여러 번 돌려도 안전). 결과 파일 안의 옛 경로 (지문·조건 파일) 도 같이 고치고, 옮긴 뒤 resume (같은 명령 → 모두 건너뜀) 을 확인한다.

## B. `~/.claude/CLAUDE.md` 의 5 번 (ckpt 경로 규칙) 에 한 줄 더함

   - workdir 설정 폴더 (`k=v`) 와 lora_ckpt 의 hp 폴더는 이름이 달라도 된다. 대응은 `record/train/train_settings.txt` 의 `lora_dir` 과 프로젝트의 대응표 (`research_log/<topic>/workdir_lora_map_*.tsv`) 로 본다.

## C. `ROOT/CLAUDE.md` 의 "폴더 규칙" 에서 바꿀 줄

아래 두 줄을:

> - `utils_local/<pkg>/` = 실험 code 만. agent 점검 (시험·env check·ckpt check·gpu guard·monitor·Codex review) 은 `utils_local/check/` 와 `shells/others/check/` 에만.
> - `shells/others/exp_main/<topic>/run_<TODO>.sh` = Notion TODO 하나에 shell 하나 (머리말: Exp·목적·판정 기준·선행·Run/Detach/Dry-run·Env → 1. [Parser] → 2. [Run] → [Done]).

다음으로 바꾼다:

- `utils_local/<pkg>/` = 실험 code 만. agent 점검 (시험·env check·ckpt check·gpu guard·monitor·Codex review) 은 `utils_local/check/` 와 `shells/others/check/` 에만.
- shell 트리 (2026-11-18; 자세히는 `research_log/physical_aware/LAYOUT_261118.md`):
  - `shells/{online,offline}/main_results/<topic>/{baselines,ours}/run_<method>_<model>.sh` = method 하나·바탕 모델 하나의 학습 → 생성 → 평가. 값은 `k=v` 환경변수로 덮어쓴다. 로직은 몸통에 두고 이 파일은 얇게 유지한다.
  - `shells/{online,offline}/main_results/<topic>/make_table_<model>.sh` = method 사이 비교 표.
  - `shells/{online,offline}/exp_add/<topic>/run_<ID>.sh` = 분석 실험.
  - `shells/others/<topic>/` = 몸통, `shells/others/check/` = 점검.
  - 머리말: Exp·목적·판정 기준·선행·Run/Detach/Dry-run·Env → 1. [Parser] → 2. [Run] → [Done].
- 결과 폴더는 `shells/others/_paths.sh` (python 은 `utils_local/common/wd_layout.py`) 로만 조립한다: `workdir/<ckpt>/<method>/<k=v>/…/seed=S/{eval/<topic>/<bench>/<eval setting>, results/<eval setting>, record}`, 비교 표 `workdir/<ckpt>/_tables/`, 분석 실험 `workdir/_analysis/`.

`shells/others/check/…` 경로 (`pytest.sh`, `smoke.sh`, `gpu_wait.sh`, `codex_review.sh`) 는 전달 script 가 있어 그대로 동작하므로, "환경" 절과 규칙 1·5, 전역 규칙 6 은 고치지 않아도 된다.

**적용 전 확인할 것**: `shells/check`·`shells/common/physical_aware`·`shells/exp_main` 의 본체가 `shells/others/` 로 옮겨진 것 (2026-11-18 12:01) 을 최종 자리로 둘지 owner 가 정한다. 되돌리면 위 "shells/others/check" 줄을 `shells/check` 로 쓴다.
