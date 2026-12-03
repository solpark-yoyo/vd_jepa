# utils_local 크기 원인과 빼는 안 (2026-11-20, 읽기만 — 아직 옮기지 않음)

결론: utils_local 535M 중 529M 가 `third_party/` (공식 code 사본 6 개). 우리 code 는 약 6M. 6 개 모두 우리가 고치지 않은 원본 (git diff 0; 패치는 이미 utils_local 밖 사본·stub 으로 따로 있음) 이라 통째로 `ROOT/third_party/<repo>/` 로 뺄 수 있다. 그 안에서도 쓰지 않는 Open-PhyGDPO (216M) 와 PhyGenBench_mirror (7M) 는 commit 을 기록하고 지울 후보.

## 1. repo 별 크기 (MiB)
| repo | 합계 | .git | 가중치 (.pt·.pth·.safetensors·.bin) | 영상·이미지 | data (csv·json·txt…) | 우리 code 가 쓰는 것 |
|---|---|---|---|---|---|---|
| Open-PhyGDPO @ e51ad86 | 216 | 75 | 0 | 61 (img/ 43M gif 등) | 67 (PhyAugPipe/videophy/evaluated_score/*.csv 등) | 없음 (평가 protocol 참고만, 사용자 11-18) |
| VideoREPA @ 8d581dc | 175 | 50 | 2 | 30 (assets/ 27M) | 59 (finetune/openvid/openvid_{6w4,3w2}.csv 57M — 쓰지 않음) | `evaluation/videophy`·`evaluation/VIDEOPHY2`·`inference/{generate.py,videophy.txt,videophy2.csv}` |
| PhysVid @ 077db91 (.git 없음) | 53 | 0 | 0 | 52 (docs/ 53M, teaser 등) | 0 | `physvid/` (1.2M) — physvid_gen.py |
| PhyGenBench @ f8642cb | 38 | 18 | 0 | 17 | 0 | `PhyGenBench/prompts.json`, `PhyGenEval/` (작업공간 복사본에 패치) |
| WMReward @ f2af537 (+ submodule vjepa2 @ c2963a4) | 28 | 16 | 0 | 11 | 0 | `compute_wmreward.py`·`utils.py`·`vjepa2/` — wmreward_bon.py |
| PhyGenBench_mirror_6afd52f | 7 | 2 | 0 | 2 | 0 | 없음 (처음 잘못 받은 다른 저장소, SOURCE_PhyGenBench.md) |

가중치는 이미 ckpt 에 있다 (평가기 `ckpt/original_ckpt/evaluator/phyeval/…`, baseline `ckpt/original_ckpt/baselines/{videorepa,physvid}/…`). third_party 안 가중치는 VideoREPA 의 2M 뿐 (작은 설정·tokenizer 류).

## 2. 고쳤는지 (a 원본 그대로 / b 고침)
| repo | git status | 판정 | 패치 자리 |
|---|---|---|---|
| Open-PhyGDPO | 4 D (11-20 정리에서 지운 깨진 symlink 4 개, 그 외 0) | a | 없음 |
| VideoREPA | 0 | a | 없음 (VideoREPA 공식 inference 는 그대로 부름) |
| PhyGenBench | 0 (?? __pycache__ 5 만, 추적 파일 수정 0) | a | `utils_local/physbench/phygenbench_eval.py` 의 PATCH 표 (실행 때 작업공간 복사본에만 적용) + `utils_local/physbench/phygen_stubs/` |
| WMReward | 0 | a | 없음 |
| PhyGenBench_mirror_6afd52f | 0 | a | 없음 |
| PhysVid | (.git 없음, SOURCE 에 "원본은 고치지 않는다") | a (확인: commit 077db91 과 diff 는 다시 받아야 가능) | 없음 |

→ b (우리가 고친 원본) 는 없다. 패치·stub 은 이미 utils_local 의 우리 code 에 있다.

## 3. 빼는 안
| 안 | 무엇을 | 자리 | 줄어드는 utils_local | 고칠 참조 (code / 문서) |
|---|---|---|---|---|
| A (추천) | third_party 6 개 통째로 + SOURCE_*.md | `ROOT/third_party/<repo>/` (utils_local 밖, ROOT 바로 아래) | 529M → utils_local 약 6M | code 42 파일 (`utils_local/third_party/…` 문자열 또는 `os.path.join(ROOT, "utils_local", "third_party", …)`: VideoREPA 34, WMReward 5, PhysVid 4, PhyGenBench 4; 겹침 있음) / 문서 약 16 |
| A-1 | A 안에서 쓰지 않는 Open-PhyGDPO·PhyGenBench_mirror 를 지움 (commit·URL 은 SOURCE_*.md 에 남음, 다시 `git clone` 가능) | – | 223M 더 줄어듦 | code 0 / 문서 1 |
| A-2 | 남기는 repo 의 .git (VideoREPA 50M·PhyGenBench 18M·WMReward 16M) 을 지움 (commit 은 SOURCE_*.md 에) | – | 84M | 0 (단 WMReward submodule 판 확인용 .git 이 없어짐) |
| A-3 | 쓰지 않는 큰 data·media: VideoREPA `finetune/openvid/*.csv` 57M·`assets/` 27M, PhysVid `docs/` 53M | 지움 또는 `examples/assets/third_party/` | 137M | 0 |
| B | 공식 code 를 `ROOT/baselines/<repo>/` 로 (ori_memo 의 `baselines/` 와 같은 이름) | | A 와 같음 | A 와 같음 |

추천 = A (+ A-1). 근거: ori_memo 도 공식·외부 code 를 utils_local 밖 ROOT 바로 아래 (`baselines/`) 에 둔다. 다만 여기는 baseline (VideoREPA·PhysVid·WMReward) 과 평가기 (PhyGenBench, VideoREPA 의 VideoPhy 평가 code) 가 섞여 있어 `baselines/` 보다 `third_party/` 가 맞다. 가중치는 이미 ckpt 에 있으므로 code 만 옮기면 된다. 옮긴 뒤 utils_local 은 우리 code 만 남는다 (CLAUDE.md "utils_local/<pkg>/ = 실험 code 만" 과 맞음).

## 4. 옮길 때 순서 (사용자 확인 뒤)
1. 참조 42 파일을 `third_party/<repo>` 로 고침 (python 은 `os.path.join(ROOT, "third_party", …)`), `env/Dockerfile`·`.gitignore`·`out.sh`·`in.sh`·`upload.sh` 가 utils_local 을 통째로 다루는지 확인.
2. Codex 2 round → pytest·DRY_RUN → `mv utils_local/third_party third_party`.
3. 돌고 있는 실행이 쓰는 repo (지금 B21 = VideoREPA 평가 code·WMReward) 는 끝난 뒤.
