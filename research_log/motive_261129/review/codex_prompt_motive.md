You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적: NVIDIA MOTIVE (Motion Attribution for Video Generation, arXiv 2601.08828, https://arxiv.org/abs/2601.08828 ; project page https://research.nvidia.com/labs/sil/projects/MOTIVE/ ; 공식 code 없음) 를 Wan2.2-TI2V-5B (diffusers) 위에 재구현한 code.
motion mask (AllTracker flow, baselines/alltracker) 로 가중한 diffusion loss 의 gradient 를 Fastfood JL 투영해 query 와 cos influence 를 구하고, majority vote 로 학습 data 10% 를 골라 fine-tune 한 뒤 VideoPhy-2·VBench Dynamic degree 로 비교한다.
프로젝트 규칙: 모든 단계 batch·tqdm·같은 명령으로 resume, --num_gpus N (N 과 무관하게 결과·seed 같음), 실험 규모가 다르면 출력 폴더 분리. 설계 메모: research_log/motive_261129/DESIGN.md. 공용 code (utils_local/common, jepa_reward, lora_train, physbench, phyco) 는 읽기만 하는 대상.
논문 식과 다르게 구현된 곳이 있으면 함께 지적하라.
