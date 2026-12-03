# third_party 옮기기 — 지문 호환 처리 안 (2026-11-20, 안만; code 는 아직 고치지 않음)

결론: `utils_local/third_party/{VideoREPA,PhysVid,PhyGenBench,WMReward}` → `ROOT/third_party/` 로 옮기려면 경로 상수 7 개 파일 + shell 27 개 + 시험 7 개를 고쳐야 하고, 그중 **자기 code 지문을 남기는 3 곳** (vrepa_gen `wrapper_sha`, phygenbench_eval `wrapper`, B19 `EVAL_ID` 의 `code_fp`) 은 "자리만 옮김" 을 같은 지문으로 인정하는 호환 규칙이 있어야 옛 결과에서 이어 갈 수 있다. 사용자 결정 (11-20): 이번에는 옮기지 않고 그대로 둠.

## 1. 지문별 문제와 호환 안
| 자리 | 지금 지문 | 옮기면 | 호환 안 |
|---|---|---|---|
| `utils_local/physbench/vrepa_gen.py:125` (`wrapper_sha` = 자기 파일 sha256) | 파일 내용 | `OFFICIAL` 경로 상수 한 줄이 바뀌어 sha 가 바뀜 → B15·B15vp2·VideoREPA 행 생성의 `gen_conf.json` 대조에서 멈춤 | 경로 상수를 지문에서 뺌: sha 를 낼 때 `OFFICIAL = …` 줄 (또는 `# path:` 표시 줄) 을 지운 내용으로 계산하고 `fp_version` 을 올림. 옛 `gen_conf` (fp_version 없음) 는 "옛 방식 sha 를 옛 줄로 다시 계산해 같으면 새 지문으로 갈아씀" (videophy_eval 의 v1 → v2 갈아쓰기와 같은 방식) |
| `utils_local/physbench/phygenbench_eval.py:306` (`wrapper` = 자기 파일 sha) | 파일 내용 | `OFFICIAL` 상수 줄 → 같은 문제 (B19 PhyGenBench 점수) | 위와 같음. 공식 code 쪽 `tree_id()` 는 상대 경로·내용만 써서 옮겨도 그대로 (고칠 것 없음) |
| `shells/online/exp_main/vjs_lora/lora_ranks_hold_on_ref_benches.sh` (B19 `EVAL_ID` 의 `code_fp`) | `sha256sum` 출력 (파일 경로 + 내용) 을 다시 sha | 목록의 `utils_local/third_party/…` 경로 문자열이 바뀌어 지문이 바뀜 → `run_id.txt` 대조에서 멈춤 | `code_fp` 를 "각 파일의 (공식 repo 안 상대 경로, sha)" 로 바꾸고 `run_id` 에 `fp=v2` 표시; 옛 `run_id.txt` 는 옛 방식으로 다시 계산해 같으면 v2 로 갈아씀 |
| `videophy_eval.py` record 지문 | 평가기 ckpt 경로·파일, video sha | 공식 code 경로는 지문에 없음 | 고칠 것 없음 (경로 상수 `TP` 만) |
| `physvid_gen.py`, `wmreward_bon.py` | 공식 code 경로를 지문에 넣지 않음 (확인 필요: physvid 생성 조건 파일) | 경로 상수만 | 경로 상수만 |
| `lora_train/losses/repa.py`·`cogvideox.py`·`b5_metrics.py` | 주석의 출처만 | – | 주석만 |

## 2. 고칠 파일 수 (11-20 grep, `utils_local/third_party` 또는 `"utils_local", "third_party"`)
- 실험 python 9: vrepa_gen, phygenbench_eval, videophy_eval, physvid_gen, wmreward_bon, make_prompt_sets (경로 상수), repa·cogvideox·b5_metrics (주석).
- shell 27 (VideoREPA 평가 code·WMReward·PhysVid 경로를 넘기는 run·몸통), 시험 7, 도구 1 (`rename_shells_261120.py --third_party` 가 이미 경로 바꾸기를 함).
- 문서: CLAUDE.md·README.md·`SOURCE_*.md` 자리 안내.

## 3. 영향 TODO (옛 결과에서 이어 갈 때)
- 지문 때문에 멈출 수 있는 것: B15·B15vp2 (vrepa_gen), B19 (EVAL_ID·phygenbench wrapper), 본 표의 VideoREPA·PhyGenBench 평가 단계 (bench_rows_*).
- 경로만 바뀌는 것: B13·B21·B24 (WMReward), PhysVid 행 (physvid_gen), VideoPhy·VideoPhy-2 평가 (videophy_eval).

## 4. 순서 (사용자 확인 뒤)
1. 위 3 곳의 호환 규칙 (+ pytest: 옛 지문 파일로 이어 가기 시험) → Codex 2 round.
2. `rename_shells_261120.sh --third_party` 의 대상에 실험 python 9 개를 넣음 (지금은 code 지문 때문에 실험 python 을 제외함).
3. DRY_RUN 비교 (옮기기 전후 같은 경로·지문) → 돌고 있는 실행이 없을 때 mv.
