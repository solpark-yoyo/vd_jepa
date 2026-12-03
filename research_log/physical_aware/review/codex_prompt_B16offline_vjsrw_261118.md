You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적 (purpose): offline (H100) 본 실험 shell shells/offline/main_results/run_B16.sh 에 arm vjs_rw (reward-weighted L_base; 가중치 = 학습 clip 원본 OpenVid 영상의
정확 VJS (V-JEPA 2, T 16 · 4 fps · center) → lora_train/rw_weights.py 로 w = n·softmax(z/β), 그룹 all) 를 더함. 바탕 모델 두 개 (Wan2.2-TI2V-5B, CogVideoX-5B 공식 480×720×49),
arm = base, videorepa (VideoREPA TRD 재학습), aprx_vjs_loss, vjs_rw (+ baseline, CogVideoX 는 videorepa_released), 평가 = VideoPhy 344 prompt · seed 42 (VideoREPA 평가 방식).
모든 arm 이 같은 clip·step·seed·optimizer. 요구: batch 인자, 같은 명령으로 이어 하기 (설정이 다르면 섞지 않고 멈춤), tmp → rename, kill = 중단, DRY_RUN 은 아무것도 쓰지 않음.
프로젝트 경로 규칙 (사용자 지정): 결과 = workdir/, 학습 LoRA·resume.pt = ckpt/lora_ckpt/ours/<바탕>/<loss>/<ID>/<hp>/seed=S/, baseline 재학습 = ckpt/lora_ckpt/baselines/videorepa/<바탕>/<ID>/<hp>/seed=S/.
공식 code 위치 (참고): utils_local/third_party/VideoREPA/. 호출하는 기존 code (리뷰됨): utils_local/lora_train/{train.py,rw_weights.py,losses/vjs_rw.py,cogvideox.py},
utils_local/jepa_score/measure.py, utils_local/jepa_reward/{aux_data.py,gen.py}, utils_local/physbench/{vrepa_gen.py,videophy_eval.py,vrepa_table.py,b16_verdict.py};
같은 vjs_rw 를 쓰는 Wan B9 몸통 shells/common/physical_aware/B9.sh. 시험: utils_local/check/tests/physbench/test_b16_offline.py.
