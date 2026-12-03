You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.

목적 (purpose): B20 = 바탕 모델 Wan2.2-TI2V-5B (LoRA 없음) 로 같은 VideoPhy prompt 를 여러 seed 로 생성 → 정확 VJS (V-JEPA 2 JEPA-SCORE) 측정 → prompt 안 VJS 순위로 상위·하위 k 목록.
B21 = 그 영상에 VideoPhy PC (VideoCon-Physics 평가기) 와 WMReward reward (공식 scorer 의 V-JEPA 2 surprise, reward = −surprise) 를 재고 VJS 와 prompt 안 Spearman·순열 검정·상위/하위 PC 차 (offline 만 판정, online 은 판정 안 함).
공식 code 위치 (고치지 않음): utils_local/third_party/WMReward/ (facebookresearch/WMReward, utils.py compute_vjepa_loss_sliding_window, generator_i2v_multinode.py rejection), utils_local/third_party/VideoREPA/evaluation/videophy/.
요구 (모든 묶음): batch 인자; 같은 명령으로 이어 하기 (끝난 단위 건너뜀, 설정이 다르면 섞지 않고 멈춤); tmp → rename; kill·Ctrl-C = "중단" 기록; DRY_RUN 은 아무것도 쓰지 않음;
online (4090 공용, conda env vd, GPU_LOCK flock) 과 offline (H100 image) shell 두 벌, 몸통은 shells/others/physical_aware/ 하나. 결과는 results/·eval/·record/ 세 폴더.
경로 규칙 (사용자 지정 2026-11-19): workdir/<online|offline>/exp_main/<ckpt>/<method>/<k=v>/{results/<prompt_name>, eval/physical_aware/<bench>/<N>, record/<prompt_name>/<N>},
  공용 workdir/<mode>/exp_main/<ckpt>/{_tables,_runs,_data}/physical_aware/…, method 가 아닌 분석 실험 workdir/_analysis/physical_aware/<ID>/; 조립은 shells/_paths.sh·utils_local/common/wd_layout.py 만.
관련 기존 code (호출만 함): utils_local/jepa_reward/gen.py, utils_local/jepa_score/{measure.py,vjepa2_score.py}, utils_local/physbench/videophy_eval.py,
  utils_local/physical_aware/{wmreward_bon.py,b11_pairs.py,b5_metrics.py,b10_approx.py,b10_report.py,b7_report.py}, shells/others/physical_aware/{_todo.sh,B11.sh,B13.sh}, shells/_paths.sh, shells/_common.sh.
시험: utils_local/check/tests/physical_aware/test_b20_b28.py.
