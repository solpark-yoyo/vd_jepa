#!/bin/bash
# official_all_models
# run_all
# =====================================================================================================
# Exp: main_results / physical_aware — 정석 설정으로 모든 method 를 학습 → 생성 → 평가 → 표 (offline 서버용, 4090 에서는 DRY_RUN 만)
#   Wan2.2-TI2V-5B : 704×1280×121, 50 step, CFG 5, flow shift 5, 24 fps (공식 model card)
#   Wan2.1-T2V-1.3B: 480×832×81, 50 step, CFG 6, flow shift 8, 16 fps (공식 model card · PhysVid 공식 설정), PhysVid 행 포함
#   CogVideoX-5B   : 480×720×49, 50 step, CFG 6 (dynamic), DPM trailing, 8 fps (VideoREPA 공식 inference)
#   평가: 벤치마크마다 자기 공식 prompt 로 따로 생성 — VideoPhy 344 · VideoPhy-2 590 · PhyGenBench 160, seed 42. 학습: shells/offline/physical_aware/_cfg.sh (학습 clip 전체 · 200 step)
# Run:     bash shells/offline/exp_main/_all/official_all_models.sh     (끊기면 같은 명령; 끝난 단계는 건너뜀)
# 일부만:  MODELS="wan21" ONLY="baseline physvid" bash …      Dry-run: DRY_RUN=1 bash …
# 결과:    workdir/{Wan2.2-TI2V-5B-Diffusers,Wan2.1-T2V-1.3B-Diffusers}/<method>/…, 표 workdir/<ckpt>/_tables/physical_aware/videophy/<setting>/main/
# =====================================================================================================
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"; rc=0
for m in ${MODELS:-wan wan21 cogvideox}; do
  case "${m}" in wan|wan21|cogvideox) ;; *) echo "[official] MODELS 는 wan · wan21 · cogvideox: ${m}" >&2; exit 2;; esac
  echo "########## ${m}"; bash "${D}/all_methods_$([[ ${m} == wan ]] && echo wan22 || echo "${m}").sh" || { r=$?; [[ ${r} == 130 ]] && exit 130; rc=1; }
done
[[ ${rc} == 0 ]] && echo "[Done] run_all_official" || echo "[official] 일부 실패 (같은 명령으로 다시)"; exit "${rc}"
