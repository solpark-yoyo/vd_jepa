You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적 (purpose): B26 = VJS 저VRAM 근사: 정확 VJS (J = ∂(token 평균 embedding)/∂x 전체 → 특이값 → Σ log σ) 계산은 그대로 두고 정밀도 (bf16)·입력 해상도 (r×r)·jac chunk 만 바꾼 arm 이, B7 의 IntPhys 2 짝 (같은 scene 의 Possible/Impossible) 에서 정확 VJS 와 짝 방향 일치 ≥ 0.8 이면서 peak VRAM (torch.cuda.max_memory_allocated) 과 시간이 정확의 0.5 배 이하인가. 확률적 trace 추정·rSVD 는 쓰지 않음. B7 결과 (목록·정확 score·timing) 는 읽기만. peak VRAM·시간은 record/ 에 반드시 남김.
공식 code 위치: 정확 VJS 구현 utils_local/jepa_score/vjepa2_score.py (jepa_score), 비교 틀 utils_local/physical_aware/{b10_report.py,b7_report.py} (B7·B10 판정 code).
요구 (모든 묶음): batch 인자; 같은 명령으로 이어 하기 (끝난 단위 건너뜀, 설정이 다르면 섞지 않고 멈춤); tmp → rename; kill·Ctrl-C = "중단" 기록; DRY_RUN 은 아무것도 쓰지 않음;
online (4090 공용, conda env vd, GPU_LOCK flock) 과 offline (H100 image) shell 두 벌, 몸통은 shells/others/physical_aware/ 하나. 결과는 results/·eval/·record/ 세 폴더.
경로 규칙 (사용자 지정 2026-11-19): workdir/<online|offline>/exp_main/<ckpt>/<method>/<k=v>/{results/<prompt_name>, eval/physical_aware/<bench>/<N>, record/<prompt_name>/<N>},
  공용 workdir/<mode>/exp_main/<ckpt>/{_tables,_runs,_data}/physical_aware/…, method 가 아닌 분석 실험 workdir/_analysis/physical_aware/<ID>/; 조립은 shells/_paths.sh·utils_local/common/wd_layout.py 만.
관련 기존 code (호출만 함): utils_local/jepa_reward/gen.py, utils_local/jepa_score/{measure.py,vjepa2_score.py}, utils_local/physbench/videophy_eval.py,
  utils_local/physical_aware/{wmreward_bon.py,b11_pairs.py,b5_metrics.py,b10_approx.py,b10_report.py,b7_report.py}, shells/others/physical_aware/{_todo.sh,B11.sh,B13.sh}, shells/_paths.sh, shells/_common.sh.
시험: utils_local/check/tests/physical_aware/test_b20_b28.py.
