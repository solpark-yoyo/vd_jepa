#!/bin/bash
# B20·B21·B28 공통 틀 (source 만): B20 영상 묶음 (바탕 모델 Wan2.2-TI2V-5B, LoRA 없음, 같은 prompt × 여러 seed) 의 폴더·입력을 정한다.
#   부르는 쪽 (gen_rank_body.sh·gen_rank_corr_body.sh·vjs_triplets_body.sh) 이 _todo.sh 를 source 한 뒤 (die·DRY_RUN·ROOT·ORI_DIR 가 있어야 함) source.
#   값 (run_B2x.sh 가 정함; B21·B28 은 B20 과 같은 값이어야 같은 폴더를 읽음): B20_PROMPT_SRC B20_BUNDLE B20_N_PROMPTS B20_N_SEEDS B20_SEED0
#     B20_GEN_H B20_GEN_W B20_GEN_T B20_NFE B20_JT B20_JSTRIDE
#   폴더 (workdir 규칙 2026-11-19, shells/others/_paths.sh): method = vjs_rank (학습 없음), MDIR = workdir/<mode>/exp_main/<ckpt>/vjs_rank/
#     영상 MDIR/results/<prompt_name>/v<prompt 글 hash>_s<seed>.mp4, 생성 기록 MDIR/record/<prompt_name>/<N>/gen (list.csv·latent; 영상 없음),
#     정확 VJS MDIR/record/<prompt_name>/<N>/vjs, 순위 MDIR/eval/physical_aware/vjs/<N>/, u_mag MDIR/eval/physical_aware/pgml_metrics/<N>/metrics.jsonl
#   정하는 것: WAN JM CKPT SETTING MDIR RESULTS_DIR RECORD_DIR EVAL_VP_DIR EVAL_VP2_DIR G VJS_DIR RANK_DIR MET_FILE B20_COND_TXT fsha()
WAN="${WAN_CKPT:-${ORI_DIR}/ckpt/original_ckpt/ours/Wan2.2-TI2V-5B-Diffusers}"
JM="${MODEL_KEY:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256}"
CKPT="$(basename "${WAN}")"
for k in PROMPT_SRC BUNDLE N_PROMPTS N_SEEDS SEED0 GEN_H GEN_W GEN_T NFE JT JSTRIDE; do v="B20_${k}"; [[ -n "${!v}" ]] || die "${v} 가 비었음 (run_B2x.sh)" 2; done
[[ -f "${B20_PROMPT_SRC}" ]] || die "prompt 파일 없음: ${B20_PROMPT_SRC}" 3
fsha() { if [[ -n "$1" && -f "$1" ]]; then sha256sum "$1" | cut -c1-16; else echo none; fi; }
SETTING="$(wd_setting "${B20_BUNDLE}" "${B20_SEED0}" "${B20_N_SEEDS}" "${B20_GEN_H}x${B20_GEN_W}x${B20_GEN_T}")" || die "setting 이름 실패" 2
# 묶음 이름의 prompt 수 (vpfirst2 → 2, vp10 → 10) 와 실제로 쓰는 prompt 수가 같아야 함 (폴더 이름이 내용을 말하게)
N_SRC="$(PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 /usr/bin/env "${PY}" -c 'import sys; from utils_local.jepa_reward.gen import read_prompts; print(len(read_prompts(sys.argv[1])))' "${B20_PROMPT_SRC}")" \
  || die "prompt 파일을 읽지 못함 (gen.read_prompts): ${B20_PROMPT_SRC}" 2   # gen.py 와 같은 parser (csv 머리줄 제외; Codex r3)
N_USE=$(( B20_N_PROMPTS > 0 && B20_N_PROMPTS < N_SRC ? B20_N_PROMPTS : N_SRC ))
PN="$(wd_prompt_n "${SETTING}")"; [[ "${PN#first}" == "${N_USE}" ]] || die "묶음 ${B20_BUNDLE} (prompt ${PN}) 과 쓰는 prompt 수 ${N_USE} 가 다름" 2
MDIR="$(wd_method_dir "${CKPT}" vjs_rank)" || die "method 폴더 이름 실패" 2
wd_set_dirs "${MDIR}" "${SETTING}" || die "폴더 이름 실패 (같은 results 폴더에 다른 생성 조건이 있음)" 2
G="${RECORD_DIR}/gen"; VJS_DIR="${RECORD_DIR}/vjs"
RANK_DIR="$(wd_eval "${MDIR}" vjs "${SETTING}")"; MET_FILE="$(wd_eval "${MDIR}" pgml_metrics "${SETTING}")/metrics.jsonl"
# B20 의 생성·VJS 조건 (B21·B28 이 같은 값인지 record 의 b20_cond.txt 와 맞댐)
B20_COND_TXT="$(printf '%s\n' "prompt_src=$(fsha "${B20_PROMPT_SRC}")" "bundle=${B20_BUNDLE}" "n_prompts=${N_USE}" "n_seeds=${B20_N_SEEDS}" \
  "seed0=${B20_SEED0}" "gen=${B20_GEN_H}x${B20_GEN_W}x${B20_GEN_T} nfe ${B20_NFE}" "vjs=T ${B20_JT} stride ${B20_JSTRIDE} center" "wan=${WAN}" "vjepa=${JM}")"
