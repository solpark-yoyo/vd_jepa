# TODO 번호 (B1~B28) 를 이름·관리 키에서 빼는 안 (2026-11-20, 조사·안 — 아직 고치지 않음)

결론: 번호가 경로·키로 쓰이는 곳은 6 묶음. **바꿔도 resume·지문에 영향 없는 것** (shell 주석·log 첫 줄·shell 본체 helper 이름·`TODO_ID=` 배정·research_log 문서) 은 spectral·vjs 정리와 함께 의미 이름으로 바꾼다. **workdir·ckpt 폴더 이름·python 모듈 이름·json 의 "todo" 값** 은 resume·code 지문에 들어가므로 이번에는 그대로 두고, 실험 key 는 shell 파일 이름에서 자동으로 정한 뒤 한 곳의 대응표 (`EXP → 옛 key`) 로 옛 경로를 계속 쓰게 한다. 번호는 `shells/README.md` 의 대응표 한 곳에만 남긴다.

## 1. 번호가 쓰이는 곳 (11-20 grep)
| 묶음 | 개수 | 예 | 바꾸면 영향 | 안 |
|---|---|---|---|---|
| A. shell 진입 파일 이름 | 0 (11-20 1 차에서 끝남) | `full_vjs_separates_phys.sh` | – | 끝 |
| B. shell 몸통·helper 이름 (`shells/others/physical_aware/`) | 27 (`B1.sh`…`B28.sh`, `B_reward.sh`, `B_pending.sh`, `_b9_dirs.sh`, `_b20_frame.sh`) + 옛 판 `others/exp_main/physical_aware/run_B1..B4.sh` 6 + check `run_B16_smoke/memtest.sh` 2 | `B6.sh` (B6·B6_main·B6_jsgd·B7 공용) | 없음 (`wd_shell` 로 찾음, 지문 아님) | 바꿈: 몸통 = 진입 shell 과 같은 의미 이름 (예 `B6.sh` → `aprx_vjs_body.sh`, `B9.sh` → `lora_loss_arms_body.sh`, `_b20_frame.sh` → `_gen_rank_frame.sh`; check `run_B16_smoke.sh` → `cogvideox_backend_smoke.sh`) |
| C. `TODO_ID=<번호>` 배정 | 59 shell (B1~B28, B6_main, B6_jsgd, B16_smoke, B16_memtest, B17_probe) | `TODO_ID=B9` | 이 값이 아래 D 의 경로 key 로 쓰임 | 바꿈 (아래 3 절): 배정 줄을 지우고 `_todo.sh` 가 `EXP="$(basename "$0" .sh)"` 로 정함 |
| D. workdir 경로의 번호 | 폴더 43 (`workdir/online/physical_aware/B*/` 19 묶음, `_runs/physical_aware/B20·B21·B24·B28/`, `_analysis/physical_aware/B26/`, `exp_main/physical_aware/online_n10/B1`) | `workdir/_analysis/physical_aware/B26/` | **큼**: `wd_analysis "${TODO_ID}"`·`wd_run … ${TODO_RUN_ID:-${TODO_ID}}` 로 조립 → 바꾸면 끝난 결과를 못 찾음 | 그대로 (옛 key 대응표로 계속 씀). 옮기기는 workdir 이동 도구 수정 때 |
| E. ckpt LoRA 경로의 번호 | `lora_ckpt/…/<loss>/<ID>/` 16 폴더 (B9 6, B16 4, B14 3, B18 2, B16_smoke 1) | `lora_ckpt/ours/Wan2.2…/base/B9/<hp>/seed=0` | **큼**: resume.pt·LoRA 를 이 경로로 찾음, LoRA json 에 경로가 적힘 | 그대로 |
| F. python 모듈 이름 | 33 (`utils_local/physical_aware/b1_list.py` … `b28_triplets.py`, `physbench/b16_*.py`·`b19_table.py`) | `python -m utils_local.physical_aware.b6_approx` | **큼**: code 지문 (B19 `EVAL_ID`·`code_fp`, b17 `code_fp`) 과 시험 838 개가 모듈 이름을 씀 | 그대로 (표만). 바꾸려면 지문 호환 처리 (third_party 안과 같은 방식) 뒤 |
| G. json·log 의 key | `<ID>.json` 의 `"todo"`, LOOP_RESULTS 제목, progress event | `"todo": "B20"` | 작음 (판정 파일 이름 `eval/<ID>.json` 이 D 의 key 와 같음) | 파일 이름은 D 와 같이 그대로, 사람이 읽는 줄 (log 첫 줄·LOOP_RESULTS 제목) 은 "의미 이름 (번호)" 순서로 |
| H. research_log 문서·폴더 이름 | 288 (대부분 `review/code_review_B*_r*.md` 원문) | `research_log/physical_aware/pending_B9_header_edit.md` | 없음 (문서) | 리뷰 원문 (`review/`) 은 그대로 (기록), 살아 있는 계획 문서 몇 개 (`pending_B9_header_edit.md`, `B9_lora_moved_old_r1.txt`) 만 의미 이름으로 |

## 2. `TODO_ID` 를 쓰는 곳 (C 의 값이 흘러가는 곳)
| 자리 | 쓰임 | 바꾼 뒤 |
|---|---|---|
| `shells/others/physical_aware/_todo.sh` | `RES_DIR = wd_analysis "${TODO_ID}"`, `TODO_NAME` (`_TODO_NAMES[B…]`), `<ID>.json`, log `<ID>.log`, LOOP_RESULTS 블록, `need_prev B1` (선행 결과 경로) | `TODO_ID` 를 `EXP_KEY[$EXP]` (옛 key) 로 채움 → 경로·json 이름 그대로 |
| `_front_wan.sh`·`_front_cogvideox.sh` (행 shell 공용 앞단) | `TODO_ID=B9`/`B14`/`B16`/`B18` + `TODO_RUN_ID` → `wd_run`·LoRA `ckpt/lora_ckpt/…/<ID>/` | 앞단 안의 내부 값이라 그대로 (행 shell 에는 배정 줄이 없음) |
| `B9.sh`·`B14.sh`·`B15.sh`·`B16`·`B18` 등 몸통 | `${TODO_ID}` 로 LoRA·_runs 경로, `B15_RUN_ID`·`B18_RUN_ID` | 그대로 (값은 대응표에서 옴) |
| python | `utils_local/physical_aware/*` 32 파일이 메시지·key 에 번호를 씀 (예 `"todo": "B20"`), 지문에는 직접 안 들어감 | 그대로 (F 와 같음) |

## 3. 바꿀 꼴 (안)
- 진입 shell 은 `TODO_ID=` 를 쓰지 않는다. `_todo.sh` 맨 앞:
  `EXP="${EXP:-$(basename "$0" .sh)}"` → `TODO_ID="${TODO_ID:-$(exp_key "${EXP}")}"`
- `exp_key` = 한 곳의 대응표 `shells/others/physical_aware/_exp_keys.tsv` (`EXP 이름 \t 옛 key \t 노션 번호 \t 짧은 이름`), 예
  `full_vjs_separates_phys  B2  B2  그룹별 점수 구분 확인`, `aprx_vjs_matches_full_vjs  B7  B7  근사 VJS 타당성`.
  옛 key 가 있는 실험은 옛 workdir·ckpt 경로를 그대로 씀 (resume 유지). **새 실험은 표에 옛 key 를 적지 않고 EXP 이름이 곧 경로 key** (`workdir/_analysis/physical_aware/<EXP>/`).
- 표에 없는 이름이면 멈춤 (exit 2, "shells/others/physical_aware/_exp_keys.tsv 에 한 줄 더하기").
- log 첫 줄·LOOP_RESULTS 제목: `[full_vjs_separates_phys] 그룹별 점수 구분 확인 (B2)` 처럼 의미 이름이 앞, 번호는 괄호.
- shell 둘째 줄 주석: `# full VJS 가 물리 타당·위반을 구분하는가 — 그룹별 점수 구분 확인 (노션 B2)`.
- `shells/README.md`: 번호 → shell 대응표 한 곳 (지금 표를 `_exp_keys.tsv` 에서 만듦).

## 4. 순서
1. 이 표 확인 (사용자).
2. B·C·G(사람이 읽는 줄)·H(살아 있는 문서) 를 spectral·vjs·맨 위 정리와 같은 도구 묶음으로: `_exp_keys.tsv` + `_todo.sh` 수정 + 59 shell 의 배정 줄 지우기 + 몸통 27 이름 바꾸기.
3. Codex 2 round → bash -n·pytest·DRY_RUN 전후 비교 (workdir·ckpt 경로가 같아야 함) → 도는 실행 파일 빼고 mv.
4. D·E·F 는 workdir 이동 도구·지문 호환 처리와 함께 따로.
