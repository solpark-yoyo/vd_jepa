#!/bin/bash
# B21 몸통 (online·offline 공통): VJS 와 PC·WMReward 상관. _rank_corr_stage.sh 가 TODO_*·B20_* (B20 과 같은 값)·B21_* 를 정하고 source.
#   선행: B20 (같은 B20_* 값) 의 영상·정확 VJS·순위 (record/<prompt_name>/<N>/b20_cond.txt 와 eval/physical_aware/vjs/<N>/b20_ranks.csv).
#   ① VideoPhy SA·PC (B8 평가기 videocon_physics; utils_local/physbench/videophy_eval) (+ B21_VP2=1 이면 VideoPhy-2)
#   ② WMReward reward: 공식 scorer (utils_local/physical_aware/wmreward_bon.py score = facebookresearch/WMReward utils.compute_vjepa_loss_sliding_window,
#      rejection 설정) 를 B20 영상마다 (후보 표 = b21_corr cands)
#   ③ b21_corr corr (CPU): prompt 안 Spearman (VJS 대 PC·SA·VideoPhy-2 PC·WMReward reward) + 순열 검정 + 상위·하위 차. B21_JUDGE=0 (online) 은 판정 안 함.
#   폴더 (vjs_rank method 폴더, _gen_rank_frame.sh): VideoPhy → eval/physical_aware/{videophy,videophy2}/<N>/, 점수 원값 record/<prompt_name>/<N>/videophy/,
#     WMReward → record/<prompt_name>/<N>/wmreward/{candidates.csv, scores.jsonl, condition.json}, 상관 → eval/physical_aware/vjs_corr/<N>/
#   판정 …/_runs/physical_aware/B21/eval/B21.json. 이어 하기: 같은 명령 (평가기마다 끝난 video 는 건너뜀). B21 조건 (b21_cond.txt) 이 다르면 멈춤.
B21_SH_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)" || exit 1
source "${B21_SH_DIR}/../../others/_common.sh"; source "${ROOT}/shells/others/_paths.sh"
TODO_RUN_DIR="$(wd_run "$(basename "${WAN_CKPT:-Wan2.2-TI2V-5B-Diffusers}")" "${TODO_ID}")" || exit 2
TODO_LAYOUT=erc
source "${B21_SH_DIR}/_todo.sh"
need_ori
# 1. [Parser]
source "${B21_SH_DIR}/_gen_rank_frame.sh"; source "${B21_SH_DIR}/_stage.sh"
VP1="${B21_VIDEOPHY_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videocon_physics}"
VP2="${B21_VIDEOPHY2_CKPT:-${ORI_DIR}/ckpt/original_ckpt/evaluator/phyeval/videophy_2_auto}"
WM="${ROOT}/utils_local/third_party/WMReward"
WMV="${B21_VJEPA_CKPT:-${ORI_DIR}/ckpt/original_ckpt/vjepa2-vitl-fpc64-256/original/model.pth}"
for f in "${VP1}/pytorch_model.bin" "${WMV}" "${WM}/utils.py"; do [[ -e "${f}" || "${DRY_RUN}" == 1 ]] || die "없음: ${f}" 3; done
[[ "${B21_VP2}" == 1 && ! -d "${VP2}" && "${DRY_RUN}" != 1 ]] && die "VideoPhy-2 가중치 없음: ${VP2} (B21_VP2=0 으로 빼기)" 3
RANKS="${RANK_DIR}/b20_ranks.csv"
[[ "${MODE}" != online || "${B21_JUDGE}" == 0 ]] || die "online 은 판정하지 않음 (B21_JUDGE=0; 판정은 offline 본 실험)" 2
[[ "${B21_VP_CHUNK}" =~ ^[1-9][0-9]*$ ]] || die "B21_VP_CHUNK 는 양의 정수" 2
if [[ ! -f "${RANKS}" || ! -f "${RECORD_DIR}/b20_cond.txt" ]]; then
  [[ "${DRY_RUN}" == 1 ]] && echo "[B21] DRY_RUN: 선행 B20 결과 없음 (${RANKS#"${ROOT}"/}) — 명령 조립만" >&2 \
    || die "선행 B20 결과 없음: ${RANKS} (먼저 같은 B20_* 값으로 exp_add/vjs_phy/full_vjs_and_wmreward_track_pc.sh)" 3
elif [[ "$(< "${RECORD_DIR}/b20_cond.txt")" != "${B20_COND_TXT}" ]]; then
  die "B20 의 조건 (${RECORD_DIR}/b20_cond.txt) 이 지금 B20_* 값과 다름" 2
elif [[ "$(sed -n 's/^vjs_sign=//p' "${RECORD_DIR}/b20_rank_cond.txt" 2>/dev/null)" != 1 ]]; then
  die "B20 순위 설정 (${RECORD_DIR}/b20_rank_cond.txt) 이 없거나 vjs_sign 이 1 이 아님" 2
fi
CORR_DIR="$(wd_eval "${MDIR}" vjs_corr "${SETTING}")"; WMD="${RECORD_DIR}/wmreward"; ST="${RECORD_DIR}/b21_stage_times.csv"
cond_guard "${RECORD_DIR}/b21_cond.txt" "$(printf '%s\n' "videophy=${VP1}" "vp2=${B21_VP2} ${VP2}" "wmreward_ckpt=${WMV}" "n_perm=${B21_N_PERM}" "judge=${B21_JUDGE}" "min_prompts=${B21_MIN_PROMPTS}" "b20_rank=$(tr '\n' ' ' < "${RECORD_DIR}/b20_rank_cond.txt" 2>/dev/null)")"
echo "[B21] (${MODE}) ${SETTING} | VideoPhy (+VideoPhy-2 ${B21_VP2}) · WMReward (공식 scorer, ViT-L) | 순열 ${B21_N_PERM} | 판정 ${B21_JUDGE} → ${CORR_DIR#"${ROOT}"/}" | tee -a "${LOG}"
PYE=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True ${NICE:+nice -n "${NICE}"} "${PY}")
PYC=(/usr/bin/env PYTHONPATH="${ROOT}" PYTHONDONTWRITEBYTECODE=1 "${PY}")
CAPS="${RECORD_DIR}/captions.csv"
# 2. [Run]
stage b20_fp 0 "${PYC[@]}" -m utils_local.physical_aware.b20_rank fp --list "${G}/list.csv" --vjs "${VJS_DIR}" --check_only 1 \
    || die "B20 의 영상이 VJS 를 잰 뒤 바뀜 (영상 지문 다름; B20 을 다시)" 2
stage captions 0 "${PYC[@]}" -c "import csv,os,sys;r=list(csv.DictReader(open(sys.argv[1])));t=sys.argv[2]+'.tmp';f=open(t,'w',newline='');w=csv.writer(f);w.writerow(['video','caption']);[w.writerow([os.path.basename(x['video']),x['prompt']]) for x in r];f.close();os.replace(t,sys.argv[2])" \
    "${G}/list.csv" "${CAPS}" || die "caption 목록 실패"
# VideoPhy·VideoPhy-2: 공식 inference 는 넘긴 목록을 다 돈 뒤에 저장하므로 caption 을 B21_VP_CHUNK 개씩 나눠 부름 (조각마다 record 에 확정 →
#   끊겨도 끝난 조각은 건너뜀; Codex r1). 마지막에 전체 목록으로 한 번 더 불러 per_video·집계 (모두 점수가 있어 추론 없이 집계만).
vp_chunked() {   # vp_chunked <bench> <ckpt> <eval dir>
  local b="$1" ck="$2" ev="$3" cd="${RECORD_DIR}/videophy/chunks" c n=0
  if [[ "${DRY_RUN}" != 1 ]]; then
    mkdir -p "${cd}"
    "${PYC[@]}" -c "import csv,os,sys
r=list(csv.DictReader(open(sys.argv[1]))); n=int(sys.argv[3]); d=sys.argv[2]
for i in range(0, len(r), n):
    t=os.path.join(d, f'c{i // n:04d}.csv'); f=open(t+'.tmp','w',newline=''); w=csv.DictWriter(f, fieldnames=['video','caption']); w.writeheader(); w.writerows(r[i:i+n]); f.close(); os.replace(t+'.tmp', t)" \
      "${CAPS}" "${cd}" "${B21_VP_CHUNK}" || die "caption 조각 실패"
  fi
  # --batch_size: videophy (VideoCon-Physics) 는 batch 로 돎; VideoPhy-2 (videophy2) 는 공식 inference 가 영상 하나씩이라 batch 는 1 로 돎 (Codex r3)
  for c in "${cd}"/c*.csv; do
    [[ -f "${c}" ]] || continue; n=$((n + 1))
    stage "${b}_$(basename "${c}" .csv)" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "${b}" --videos "${RESULTS_DIR}" --captions "${c}" \
        --ckpt "${ck}" --eval_dir "${cd}/eval_${b}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${B21_VP_BATCH}" || return 1
  done
  stage "${b}" 1 "${PYE[@]}" -m utils_local.physbench.videophy_eval --bench "${b}" --videos "${RESULTS_DIR}" --captions "${CAPS}" --ckpt "${ck}" \
      --eval_dir "${ev}" --record_dir "${RECORD_DIR}/videophy" --batch_size "${B21_VP_BATCH}"
}
vp_chunked videophy "${VP1}" "${EVAL_VP_DIR}" || die "VideoPhy 실패 (같은 명령으로 이어서)"
if [[ "${B21_VP2}" == 1 ]]; then vp_chunked videophy2 "${VP2}" "${EVAL_VP2_DIR}" || die "VideoPhy-2 실패 (같은 명령으로 이어서)"; fi
stage wm_cands 0 "${PYC[@]}" -m utils_local.physical_aware.b21_corr cands --list "${G}/list.csv" --out "${WMD}/candidates.csv" || die "WMReward 후보 표 실패"
stage wmreward 1 "${PYE[@]}" -m utils_local.physical_aware.wmreward_bon score --cands "${WMD}/candidates.csv" --cand_root "${G}" \
    --out "${WMD}/scores.jsonl" --batch_size "${B21_WM_BATCH}" --vjepa_ckpt "${WMV}" --wm_root "${WM}" || die "WMReward 실패 (같은 명령으로 이어서)"
VP2CSV=""; [[ "${B21_VP2}" == 1 ]] && VP2CSV="${EVAL_VP2_DIR}/videophy2_per_video.csv"
stage corr 0 "${PYC[@]}" -m utils_local.physical_aware.b21_corr corr --ranks "${RANKS}" --list "${G}/list.csv" \
    --videophy "${EVAL_VP_DIR}/videophy_per_video.csv" --videophy2 "${VP2CSV}" --wmreward "${WMD}/scores.jsonl" --out_dir "${CORR_DIR}" \
    --n_perm "${B21_N_PERM}" --judge "${B21_JUDGE}" --min_prompts "${B21_MIN_PROMPTS}" || die "상관 분석 실패 (평가기 값이 빠졌으면 같은 명령으로 이어서)"
# GT [보조] 기존 metric 과의 상관 (2026-11-20): proxy 후보 (full VJS, WMReward) 마다 prompt 안 상위·하위 (B20_TOPK / seed 수) → VideoPhy PC 표
PROXY_DIR="$(wd_eval "${MDIR}" proxy_pc "${SETTING}")" || die "proxy 표 자리 조립 실패" 2
stage proxy 0 "${PYC[@]}" -m utils_local.physical_aware.b21_corr proxy --ranks "${RANKS}" --videophy "${EVAL_VP_DIR}/videophy_per_video.csv" \
    --wmreward "${WMD}/scores.jsonl" --out_dir "${PROXY_DIR}" --n_perm "${B21_N_PERM}" || die "proxy 대 PC 표 실패 (같은 명령으로 이어서)"
# 3. [Done]
[[ "${DRY_RUN}" == 1 ]] && { finish x null x; exit 0; }
J="${CORR_DIR}/b21_corr.json"; EXTRA_JSON="\"gpu_hours_stage\": $(gpu_hours_csv "${ST}")"
IFS=$'\t' read -r v msg <<< "$("${PY}" - "${J}" <<'PY'
import json, sys
r = json.load(open(sys.argv[1])); e = r["evaluators"]
f = lambda x: "n/a" if x is None else (f"{x:.3g}" if isinstance(x, float) else str(x))
one = lambda n: (f"{n}: ρ(prompt 안) {f(e[n]['rho_within_mean'])} (순열 p {f(e[n]['rho_within_perm_p'])}), ρ(전체) {f(e[n]['rho_pooled'])}, "
                 f"상위−하위 {f(e[n]['top_bottom']['diff'])} (MWU p {f(e[n]['top_bottom']['mwu_p'])})") if n in e else f"{n} 없음"
print(r["verdict"]["verdict"], " | ".join(one(n) for n in ("videophy_pc", "wmreward", "videophy2_pc", "videophy_sa")), sep="\t")
PY
)"
finish "${v}" "$(cat "${J}")" "${msg}" "${J}" "${CORR_DIR}/b21_corr.csv" "${CORR_DIR}/b21_videos.csv" "${PROXY_DIR}/proxy_pc.csv" "${ST}"
