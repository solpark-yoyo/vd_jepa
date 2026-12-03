You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적 (purpose): CogVideoX-5B 에서 LoRA loss arm 4 개 (base, videorepa = VideoREPA TRD 재학습, aprx_vjs_loss, vjs_rw) 를 같은 학습 clip (OpenVid csv 앞 8)·step 100·seed 로
4090 online (해상도 384×576×25, owner 지정) 에서 학습 → VideoREPA 공식 inference 로 VideoPhy prompt 10 개 · seed 42 생성 → VideoPhy·VideoPhy-2 → VideoREPA 표 4 열.
같은 setting 폴더에 이미 있는 B15 결과 행 (CogVideoX-5B 무 LoRA, VideoREPA-5B 공개 LoRA) 은 다시 생성하지 않고 표에 넣음 (생성 설정이 같은지 확인).
요구: batch 인자; 같은 명령으로 이어 하기 (끝난 단위 건너뜀, 학습은 resume.pt, 설정이 다르면 섞지 않고 멈춤); tmp → rename; kill·Ctrl-C = "중단" 기록;
GPU 는 compute process 가 30 분 연속 없을 때만 시작 (공용 GPU), 단계는 flock; DRY_RUN 은 아무것도 쓰지 않음.
프로젝트 경로 규칙 (사용자 지정): 결과 = workdir/, 학습 LoRA·resume.pt = ckpt/lora_ckpt/ours/<바탕>/<loss>/<ID>/<hp>/seed=S/, baseline 재학습 = ckpt/lora_ckpt/baselines/videorepa/<바탕>/<ID>/<hp>/seed=S/ (이 두 자리에 쓰는 것은 규칙대로임).
공식 code 위치 (참고 기준, 고치지 않음): utils_local/third_party/VideoREPA/ (finetune/, inference/generate.py, evaluation/videophy/).
관련 기존 code (이미 리뷰됨, 호출만 함): utils_local/lora_train/{train.py,cogvideox.py,rw_weights.py,losses/}, utils_local/physbench/{vrepa_gen.py,videophy_eval.py,vrepa_table.py,b16_verdict.py},
utils_local/jepa_score/measure.py, utils_local/check/gpu_guard.py, B15 shell shells/common/physical_aware/B15.sh (같은 setting 폴더의 앞 행을 만든 것).
