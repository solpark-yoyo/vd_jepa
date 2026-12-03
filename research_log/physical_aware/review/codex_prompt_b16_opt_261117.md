You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적 (purpose): Wan2.2-TI2V-5B 전용이던 LoRA 학습 (utils_local/lora_train/train.py, losses/*.py) 과 생성 (utils_local/jepa_reward/gen.py) 에
CogVideoX-5B 바탕 모델 backend 를 더함 (--backbone wan|cogvideox, 기본 wan). 요구: 기본값 (wan) 에서 Wan 경로의 동작·출력·resume conf 는 그대로;
CogVideoX 의 학습 목표·LoRA 형식·data 준비·생성은 VideoREPA 공식 code 를 따름; batch 인자, 같은 명령으로 이어 하기 (resume.pt, 설정이 다르면 멈춤),
tmp → rename, kill/Ctrl-C = 중단; 4090 24 GB 옵션 (offload·VAE tiling·gradient checkpointing). shell 은 4090 smoke (online) 와 H100 offline 본 실험.
공식 code 위치 (고치지 않는 참고 기준):
- utils_local/third_party/VideoREPA/finetune/ (trainer.py, models/cogvideox_t2v_align/lora_trainer.py, models/cogvideox_t2v_align/models/cogvideox_align.py,
  datasets/t2v_dataset.py, datasets/utils.py, datasets/data_transform.py, schemas/args.py, scripts/multigpu_VideoREPA_5B_lora.sh)
- utils_local/third_party/VideoREPA/inference/ (generate.py, models/cogvideox_align.py); 공식 inference wrapper (이미 리뷰됨): utils_local/physbench/vrepa_gen.py
- 설치된 diffusers 0.35.2 / peft 0.17.1 (conda env vd: ~/anaconda3/envs/vd/lib/python3.10/site-packages/)
- 작업 명세: research_log/physical_aware/review/codex_task_cogvideox_backend_261117.md
- 추가 요구 (owner, 2026-11-17): CogVideoX 의 H·W·frame·step 은 인자 (offline 본 실험 기본 = 공식 480×720×49), online smoke·online CogVideoX 학습/생성은 낮춘 해상도; 해상도가 결과 폴더 이름에 들어가 공식 해상도 결과와 섞이지 않아야 함.
- 추가 요구 (owner, 2026-11-17): --backbone cogvideox 의 optimizer = 공식 VideoREPA 설정 (finetune/trainer.py:271–343, finetune/schemas/args.py:64–74, finetune/configs/zero2.yaml, finetune/accelerate_config.yaml; accelerate 의 deepspeed auto 채움 = ~/anaconda3/envs/vd/lib/python3.10/site-packages/accelerate/accelerator.py), resume 조건에 포함, Wan 기본값은 그대로. 새 shell shells/offline/main_results/run_B16_memtest.sh = H100 에서 CogVideoX aprx_vjs_loss 480×720×49 몇 step 의 peak 메모리 기록.
