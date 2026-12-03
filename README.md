# vd_jepa — V-JEPA 2 JEPA-SCORE 실험 폴더 (ori_memo 형식)

이 폴더 (= ROOT, `utils_local/` 과 `shells/` 가 있는 곳) 하나로 실험이 돈다. 폴더 이름은 code 에 적지 않으므로 이름을 바꾸거나 다른 서버로 옮겨도 된다.
모든 명령은 ROOT 에서 실행하고, 모든 경로는 ROOT 기준이다. 규칙·환경은 `CLAUDE.md`, shell 목록은 `shells/README.md`.

## 폴더 (2026-11-20 기준)

| 폴더 | 내용 |
|---|---|
| `ckpt/original_ckpt/` | 바탕 모델 `ours/{Wan2.2-TI2V-5B-Diffusers, Wan2.1-T2V-1.3B(-Diffusers), CogVideoX-5b}`, 공용 `vjepa2-vitl-fpc64-256`, 평가기 `evaluator/phyeval/{videocon_physics, videophy_2_auto, pgml, phygenbench}`, baseline `baselines/{videorepa,physvid}/…` (목록·sha256 = `research_log/ckpt_structure_261116.md`) |
| `ckpt/lora_ckpt/` | 학습한 LoRA·resume.pt: `ours/<바탕>/<loss>/<ID>/<hp>/seed=S/`, `baselines/<방법>/<바탕>/<ID>/<hp>/seed=S/` |
| `datasets/` | `IntPhys2/{Main,Debug,HeldOut}` (평가만, CC BY-NC), `openvid/`, `ori/imagenet64*` |
| `examples/assets/` | 조건 입력 (prompt·caption, JEPA-OpenVid 기준 npz, VideoREPA reference 영상) |
| `utils_local/jepa_score/` | JEPA-SCORE v1.4 (video): 측정·분석·그림 |
| `utils_local/jepa_score_imagenet64/` | 11-06 ImageNet64 판 |
| `utils_local/jepa_reward/` | B3·B3b·B4 reward LoRA (생성·reward·DRaFT) |
| `utils_local/lora_train/` | LoRA 학습 (`train.py --loss`, backbone Wan·CogVideoX, `losses/`) |
| `utils_local/physbench/` | 물리 평가 (VideoPhy·VideoPhy-2·PhyGenBench·VideoREPA 표) |
| `utils_local/physical_aware/` | 주제 B 실험별 code (`b<ID>_*.py`) |
| `utils_local/common/` | `wd_layout.py` (workdir 경로 조립, `shells/others/_paths.sh` 와 같은 규칙), `video_out.py` |
| `utils_local/proxy/` | `openvid_zip` (zip range reader) |
| `utils_local/check/` | agent 점검: `tests/`, `env_check`, `ckpt_manifest`, `check_layout`, `gpu_guard`, `monitor`, migrate script, Codex review prompt |
| `baselines/` | 공식 code 사본 (VideoREPA·PhysVid·PhyGenBench·WMReward, 출처 `SOURCE_*.md`, 고치지 않음; 2026-11-27 `utils_local/third_party/` 에서 옮김). code 는 자리를 `BASELINES_ROOT` > `baselines/` > `../baselines/` > `utils_local/third_party/` 순으로 찾음 (python `utils_local/common/baselines.py`, shell `baseline_dir` in `shells/others/_paths.sh`) |
| `shells/` | 실행 입구·몸통·점검 (`shells/README.md`) |
| `../env/` (vd_jepa/env, 2026-11-27 ROOT 옆으로 옮김) | `Dockerfile`, `requirements*.txt`, `IMAGE.json`, `build.sh`, `load.sh`, `ddiff/`, `h100_full/` (code 는 `env_dir`: ENV_ROOT > ROOT/env > ROOT/../env) |
| `workdir/` | 결과만 (아래) |
| `research_log/` | `physical_aware/` (TODO·계획·LOOP_RESULTS·review/), `jepa_openvid/`, `ckpt_structure_*.md` |

## workdir

- 새 구조 (2026-11-19): `workdir/<online|offline>/<exp_main|exp_smoke>/<ckpt>/<method>/<k=v>/…/seed=S/{results/<prompt_name>, eval/physical_aware/<bench>/<N>, record}`, 분석 실험은 `workdir/_analysis/physical_aware/<ID>/` (자세히 `research_log/physical_aware/WORKDIR_LAYOUT_261119.md`).
- 2026-11-20 현재 새 구조로 쓰인 것은 `workdir/online/exp_main/` (B20) 뿐이다. 옛 결과 (`workdir/online/physical_aware/`, `main_results/`, `exp_add/`, `exp_main/`, `jepa_score/`) 는 아직 옮기지 않았다 (옮기기: `shells/others/check/migrate_workdir_261119.sh`, 기본은 목록만).

## 순서 (오프라인 H100)

```bash
bash ../env/load.sh                                # ddiff tar → image vd-jepa:h100 (env = vd_jepa/env)
docker run --rm -it --gpus all --shm-size 64g -v $PWD:/workspace/root -w /workspace/root vd-jepa:h100 bash
bash shells/others/check/ckpt_check.sh                    # ckpt/ 가 목록대로인지
bash shells/others/check/preflight_official.sh     # 정석 설정 입력이 다 있는지 (읽기만)
bash shells/others/check/smoke.sh                         # DRY_RUN + 단위 시험 (CPU)
bash shells/offline/exp_main/_all/official_all_models.sh
```

자세한 것: `shells/README.md`, `research_log/physical_aware/OFFLINE_RUNBOOK_261118.md`, `../env/README.md`.

## GitHub 에 없는 것 (2026-12-03, A6000 판)

- `ckpt/` : HF `ParkSol/ori_vd_jepa` 에 있음. 구조는 `research_log/ckpt_structure_261116.md`.
- `datasets/`, `workdir/`, mp4·latent·가중치 파일, `.err/.out/.log` 실행 로그, Codex 리뷰 원본 기록 (`research_log/**/review/*.jsonl`): 올리지 않음 (`.gitignore`).
- `env/` : repo 에는 작은 파일 (Dockerfile·requirements·build/load.sh 등) 만 있음. A6000 에서는 `vd_jepa/env` (ROOT 옆) 에 있고, code 는 ENV_ROOT > ROOT/env > ROOT/../env 순으로 찾음. `env/h100_full/`, `env/ddiff/` (docker tar), `env/conda_envs/` 는 올리지 않음.
- `baselines/` 중 upstream 그대로인 것은 아래 commit 으로 받는다 (`PhysVid/`, `alltracker/` 는 repo 에 포함, 출처는 `baselines/SOURCE_*.md`).

| 폴더 | upstream | commit |
|---|---|---|
| `baselines/PhyGenBench` | https://github.com/OpenGVLab/PhyGenBench | f8642cb |
| `baselines/VideoREPA` | https://github.com/aHapBean/VideoREPA | 8d581dc |
| `baselines/WMReward` | https://github.com/facebookresearch/WMReward | f2af537 |
| `baselines/WMReward/vjepa2` | https://github.com/facebookresearch/vjepa2 | c2963a4 |
| `baselines/EvalCrafter` | https://github.com/evalcrafter/EvalCrafter | 1275bda (+ `_pylib/`: `SOURCE_EvalCrafter.md` 의 pip --target) |
| `baselines/GeoPhys` | https://github.com/ChristianInterno/GeoPhys | de81c33 |
| `baselines/physics-IQ-benchmark` | https://github.com/google-deepmind/physics-IQ-benchmark | 1f86fc8 |
| `baselines/CORnet` | https://github.com/dicarlolab/CORnet | d0cc17d |
| `baselines/vonenet` | https://github.com/dicarlolab/vonenet | 3c3a0b2 |
| `baselines/VBench` | https://github.com/Vchitect/VBench | fd18b3d (.git 지운 사본) |
