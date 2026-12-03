# vd_jepa — V-JEPA 2 JEPA-SCORE (주제 B physical_aware + JEPA-OpenVid + ImageNet64)

이 폴더 (ROOT = `utils_local/` 과 `shells/` 가 있는 곳) 가 실행 위치다. 폴더 이름 (`ori_vd_jepa_<N>`) 은 코드·shell 에 적지 않는다: shell 은 자기 자리에서 위로 올라가 ROOT 를 찾고 (`shells/others/_common.sh`), python 은 ROOT 기준 상대 경로만 쓴다.
바깥 `vd_jepa/out.sh`·`in.sh` 는 `workdir`·`ckpt`·`datasets` 를 빼고 다시 넣는 script, `upload.sh` 는 HF (사용자 확인 뒤에만).

## 폴더 규칙 (ori_memo 방식)

- `utils_local/<pkg>/` = 실험 code 만. agent 점검 (시험·env check·ckpt check·gpu guard·monitor·Codex review) 은 `utils_local/check/` 와 `shells/others/check/` 에만.
- shell 트리 (2026-11-20 2 차, 사용자 확정; 자세히·번호 대응표는 `shells/README.md`):
  - `shells/` 맨 위는 `online/`·`offline/`·`others/`·`README.md` 만. online·offline 밖의 shell 은 모두 `others/` (`others/_common.sh`·`_paths.sh`·`_runtime_env.sh`·`_exp.sh`, `others/check/` 점검, `others/physical_aware/` 몸통, `others/exp_main/` 옛 판).
  - `shells/{online,offline}/exp_main/phy_aware/{spectral,vjs}/{baselines,ours}/<method>.sh` = physical aware 평가 (method 하나: 학습 → 생성 → 평가), 바탕 모델은 `MODEL` env (wan22·wan21·cogvideox). 영역마다 `make_table.sh`·`run_all.sh`. 본 표 밖 실험은 vjs/ours (우리 아이디어)·vjs/baselines (단순 실행·재현).
  - 실제 행은 `exp_main/_rows/{baselines,ours}/<method>_<model>.sh` (workdir·ckpt 경로를 정함), 두 영역 묶음은 `exp_main/_all/`. 생성 없는 보조 실험은 `exp_add/{vjs_phy,eval_repro}/`.
  - `shells/others/<topic>/` = 몸통 (`<의미 이름>_body.sh`), `shells/others/check/` = 점검.
  - **새 이름 규칙 (사용자 지정 2026-11-20, code 생성·수정 때 따름)**: `shells/<online|offline>/<exp_main|exp_add>/<묶음>/<보이고자 하는 바>.sh`. exp_main = 바탕 모델 (Wan2.1·Wan2.2·CogVideoX) 의 학습·생성·평가 (논문 본문), exp_add = 생성 없는 보조 (IntPhys 2 VJS 구분·근사 VJS·평가기 재현). 묶음 = 대상+성질 2–3 낱말 (예 `vjs_phy`), 파일 = 주장 (예 `full_vjs_separates_phys.sh`). TODO 번호·짧은 이름은 둘째 줄 주석·log 첫 줄·`shells/README.md` 대응표. `run_B<번호>.sh` 같은 번호 이름은 새로 만들지 않는다 (`check_layout` 경고). 옛 이름에서 옮기기: `shells/others/check/rename_shells_261120.sh` (대응표 `research_log/shell_rename_map_261120.tsv`).
  - 머리말: Exp·목적·판정 기준·선행·Run/Detach/Dry-run·Env → 1. [Parser] → 2. [Run] → [Done].
- 2. TODO list 는 사용자 GT 꼴 (전역 CLAUDE.md 9; GT = 노션 "1. Naive TODO list" 의 `[GT] 2. TODO List`): [보조 실험|메인 실험|아이디어 구상] 이름 / 실험 목표 / 후보·Datasets / 방법 (—> pipeline, 수치) / 결과 표. 같은 목표는 한 항목·한 shell, GT 밖·"정해지지 않음" 은 code 를 만들지 않음. code 를 만든 뒤 GT 점검표 `research_log/physical_aware/gt_check_<날짜>.md` (지금 판: `gt_check_261120.md`, TODO 는 `TODO_LIST_261124_gt.md`).
- 결과 폴더는 `shells/others/_paths.sh` (python 은 `utils_local/common/wd_layout.py`) 로만 조립한다: `workdir/<ckpt>/<method>/<k=v>/…/seed=S/{eval/<topic>/<bench>/<eval setting>, results/<eval setting>, record}`, 비교 표 `workdir/<ckpt>/_tables/`, 분석 실험 `workdir/_analysis/`.
- workdir 새 구조 (사용자 지정 2026-11-19; 위 줄의 `workdir/<ckpt>/…` 를 대체): `workdir/<online|offline>/exp_main/…`, 최종 영상 `results/<prompt_name>/`, 평가 `eval/physical_aware/<prompt_name>/<prompt 수>/`. 자세히는 `research_log/physical_aware/WORKDIR_LAYOUT_261119.md`.
  상태 (2026-11-20): 경로 조립 code (`_paths.sh`·`wd_layout.py`) 는 새 구조로 바뀌었고 새로 도는 실험 (B20) 은 `workdir/online/exp_main/` 에 쓴다. 옛 결과 (`workdir/online/physical_aware/`, `main_results/`, `exp_add/`, `exp_main/`, `jepa_score/`) 는 아직 옮기지 않았다 (`shells/others/check/migrate_workdir_261119.sh`). 옮기기 전에는 `workdir/_analysis/…` 를 읽는 shell (B6·B7 의 B1 입력 등) 이 입력을 못 찾는다.
- 새 실험 code·shell 은 GPU 실행 전에 `bash shells/others/check/check_layout.sh` (ckpt·workdir·shells 경로 규칙 점검) 를 통과해야 한다.
- `workdir/` = 결과만. `datasets/` = 입력 data. `examples/assets/` = 조건 입력. `research_log/<topic>/` = 계획·기록·review.
- `ckpt/` 는 오프라인 서버에 손으로 넣는다: 무엇을 넣는지는 `research_log/ckpt_structure_261116.md`, 확인은 `bash shells/others/check/ckpt_check.sh`. ckpt 에 파일·폴더를 더하거나 옮기면 그 문서의 "갱신 기록" 과 `utils_local/check/ckpt_manifest.json` (`python -m utils_local.check.ckpt_manifest make`) 을 같이 고친다.
- ckpt 경로 규칙 (사용자 지정, 2026-11-16; 자세히는 `research_log/ckpt_structure_261116.md` "ckpt 경로 구조"): 우리 것은 `ours/`, baseline 방법은 `baselines/<방법>/` 으로 감싼다.
  `original_ckpt/{ours/<model>, <model>, evaluator/<bench>/<model>, baselines/<방법>/{teacher,released}}`,
  학습 LoRA = `lora_ckpt/ours/<바탕>/<loss>/<ID>/<hp>/seed=S/`, baseline 재학습 = `lora_ckpt/baselines/<방법>/<바탕>/<ID>/<hp>/seed=S/` (예 `baselines/videorepa/`, `baselines/phantom/`).
  예: `original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/` → 파인튜닝 `lora_ckpt/ours/Wan2.2-TI2V-5B-Diffusers/{base,aprx_vjs_loss}/<ID>/…`.
- 하드링크·symlink 를 전제로 하지 않는다 (ROOT 밖을 가리키는 symlink 없음). 이 4090 의 datasets 는 `vd/ori_vd_0` 와 하드링크로 공간을 나누지만 code 는 모른다.

## 환경

- 오프라인: image `vd-jepa:h100` (`../env/load.sh` = vd_jepa/env, 2026-11-27 ROOT 옆으로 옮김 (code 는 `env_dir`: ENV_ROOT > ROOT/env > ROOT/../env): ddiff tar → image; python `/ddiff-base/py3.10-torch2.9.0/.venv/bin/python`, torch 2.9.0+cu126). 온라인 4090: conda env `vd` (py3.10, torch 2.5.1), `PYTHONNOUSERSITE=1`.
- python 고르기: `B_PYTHON` > image python > conda env vd (`shells/others/_common.sh`).
- 시험: `bash shells/others/check/pytest.sh` (CPU), 전체 점검 `bash shells/others/check/smoke.sh`.

## 규칙

1. GPU 사용·가중치·data 다운로드는 사용자 확인 뒤. 다른 사용자 GPU 프로세스는 건드리지 않는다 (`shells/others/check/gpu_wait.sh`).
2. 긴 작업은 항목 단위로 바로 기록하고 같은 명령으로 이어서 돈다 (resume), batch 인자를 둔다.
3. IntPhys 2 는 CC BY-NC 4.0: 평가 (B1·B2) 에만, 학습·HF 업로드 금지.
4. 대화는 한국어, 코드·식별자는 원문 그대로.
5. code·shell 을 만들거나 고치면 GPU 실행 전에 Codex 리뷰 2 round (`TOPIC=<topic> bash shells/others/check/codex_review.sh <파일 …>`, gpt-6.1-terra ultra (2026-11-20~; env MODEL·EFFORT 로 덮어씀), read-only; PATH 에 `~/.nvm/versions/node/v20.20.2/bin`). Codex 에는 경로·목적·공식 code 위치만, 우리 결론은 주지 않음. CRITICAL·MAJOR 고친 뒤 pytest·DRY_RUN, 원문은 `research_log/<topic>/review/`.
