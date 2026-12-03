# EvalCrafter 공식 code — PGML 비교의 VQA_A·VQA_T·IS·SD-Score
- 출처: https://github.com/evalcrafter/EvalCrafter, commit 1275bda05e74f295ad2585e3ebde8e95a81a15af (--depth 1). 받은 날 2026-11-29 (사용자 승인). 원본은 고치지 않음.
- 가중치: ckpt/original_ckpt/evaluator/evalcrafter/{DOVER, inception, stable-diffusion-xl-base-1.0 (fp16 파일만)}.
- _pylib/: scikit-video 1.1.11 · timm 0.9.16 · open_clip_torch 2.24.0 · ftfy 6.3.1 (pip --target --no-deps).
- 쓰는 곳: utils_local/physbench/evalcrafter_t6.py
