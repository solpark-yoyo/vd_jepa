You are reviewing research code in this folder (read-only; do not edit files).

Report, most severe first, as a markdown list with `file:line`, severity (CRITICAL / MAJOR / MINOR) and a one-line fix:
1. correctness bugs (wrong math, wrong indices, silent NaN/inf, off-by-one, wrong file read or written, resume that skips or repeats items);
2. experiment-validity problems (the verdict rule in the shell header does not match what the code computes, data leakage, seeds not fixed, wrong split);
3. shell problems (paths that only work from one folder, missing `set -o pipefail`, unquoted variables, DRY_RUN that still writes);
4. anything that writes outside the folder it should (workdir/ for results, research_log/ for notes).

Do not report style. End with one line: `VERDICT: READY` or `VERDICT: REVISE (<n> CRITICAL, <n> MAJOR, <n> MINOR)`.
Answer in Korean; keep code identifiers as they are.
