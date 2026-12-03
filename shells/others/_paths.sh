#!/bin/bash
# ===================================================================
#  workdir 결과 폴더 조립 — shell 쪽 한 곳 (owner 2026-11-18). python 쪽 = utils_local/common/wd_layout.py (같은 규칙; pytest 가 두 쪽 출력을 맞대 봄).
#  source 만 하면 함수만 정의 (부작용 없음). ROOT 는 shells/others/_common.sh 가 정함 (없으면 이 파일 위 폴더).
#
#  workdir/<online|offline>/<exp_main|exp_smoke>/<ckpt>/<method>/<k=v>/…/seed=<S>/      (2026-11-19 사용자 지정; research_log/physical_aware/WORKDIR_LAYOUT_261119.md)
#      results/<prompt_name>/<prompt>_s<seed>.mp4          wd_results <MDIR> <setting>          최종 영상은 여기에만
#      eval/physical_aware/<bench>/<N>/                    wd_eval <MDIR> <bench> <setting>      bench = videophy · videophy2 · phygenbench · pgml_metrics · vjs …
#      eval/train/                                         wd_train_eval <MDIR>                 (loss 곡선)
#      record/<prompt_name>/<N>/                           wd_record <MDIR> <setting>           (gen log, captions.csv, videophy/ 점수·지문, vjs/, cond; 영상 없음)
#      record/train/                                       wd_train_record <MDIR>               (train_log.csv, conf.json, train_settings.txt)
#  WD_MODE = online|offline (FRONT_MODE 또는 실행한 shell 자리), WD_EXP = exp_main (SMOKE=1 이면 exp_smoke). 둘 다 export (python wd_layout.py 가 읽음).
#  <prompt_name>·<N> = <setting> 에서 읽음: vp344→videophy/344 · vp10→videophy/10 · vpfirst10→videophy/first10 · vp2_590→videophy2/590 · pgb160→phygenbench/160.
#  폴더 이름에 없는 seed·해상도·step 은 record/<prompt_name>/generation.txt 로 지킴: 값이 다르면 wd_set_dirs 가 멈춤 (섞지 않음).
#  <ckpt>   = ckpt/original_ckpt/ours/ 의 폴더 이름 (Wan2.2-TI2V-5B-Diffusers, CogVideoX-5b)
#  <method> = wd_method <code 이름>: baseline · base · videorepa · videorepa_released · pgml · pgml_trans · aprx_vjs · vjs_rw · vjs_rw_temporal ·
#             lpmc_trans · vjs_infonce · vjs_infonce_temporal · vjs_draft · wmreward · baseline_authors_videos · videorepa_released_authors_videos ·
#             vjs_rank (B20·B21) · bon_base · bon_wmreward · bon_vjs (B24)
#             (code 이름: aprx_vjs_loss→aprx_vjs, vjs_rw_contrastive→vjs_rw_temporal, ours_trans_loss→lpmc_trans, pgml_loss→pgml,
#              pgml_trans_loss→pgml_trans, repa→videorepa, wmreward_bon→wmreward)
#  설정 폴더 = hyper-parameter 하나에 폴더 하나 k=v, 순서 고정 (넘기는 순서는 상관없음, 여기서 정렬):
#     공통   res clips steps lr rank
#     method alpha warmup lam_mode lam neg batch nneg K tau topk jT js beta sign group teacher layer ds coef margin ncand
#     끝     seed
#   alpha LoRA alpha · warmup warmup step · lam_mode λ 방식 (method 기본과 다를 때만 폴더; 기본 aprx_vjs·vjs_infonce* = gradnorm,
#   pgml·pgml_trans·lpmc_trans = sched) · lam λ0 · neg negative 비율 q · batch step 당 clip 수 · nneg batch 안 negative 수 · K anchor 당 positive 수 ·
#   tau InfoNCE 온도 · topk rSVD k · jT/js JEPA 창 frame 수·stride · beta/sign/group reward 가중 · teacher/layer/ds/coef/margin VideoREPA ·
#   ncand Best-of-N 후보 수 · db 선호 data (triplet DB 이름) · G GRPO group 크기 · kl GRPO KL 계수 · clip GRPO ratio clip · nfe GRPO rollout step 수.  값은 넘긴 그대로 (1e-4, 0.5). 모르는 key 는 오류.
#   학습 없는 method (baseline, videorepa_released, *_authors_videos, wmreward) 는 seed 가 없어도 됨 (예 workdir/<ckpt>/baseline/results/<setting>/).
#   code 판 지문 (옛 _t<hash>·_h<hash>) 은 폴더 이름에 넣지 않음 → record/train/train_settings.txt · record/<setting>/ 의 cond 파일.
#  <setting> = wd_setting <prompt 묶음> <seed> <seed 수> <HxWxT> → <묶음>_seed<S>[x<n>]_<HxWxT>
#     묶음: vp10 (VideoPhy 344 중 34 개마다 1 = prompts_vp10.txt) · vp344 (전체) · vpfirst<N> (videophy.txt 앞 N) · vp2_<N> (VideoPhy-2 공식 caption N)
#  비교 표  = wd_table <ckpt> <bench> <setting> <ID> [tag]  → workdir/<ckpt>/_tables/physical_aware/<bench>/<setting>/<ID>[/<tag>]
#  실행 단위 = wd_run <ckpt> <ID>                          → workdir/<ckpt>/_runs/physical_aware/<ID>   (eval/<ID>.json, record/log/<ID>.log)
#  학습 data 캐시 = wd_data <ckpt> <kind> <name>            → workdir/<ckpt>/_data/physical_aware/<kind>/<name>  (latents · repa_teacher · rw)
#  분석 실험 (LoRA method 가 아닌 것: B1–B8, B10–B12, B16_smoke, B17 …) = wd_analysis <ID> → workdir/_analysis/physical_aware/<ID>
#  LoRA 가중치 자리는 바꾸지 않음 (ckpt/lora_ckpt/…/<ID>/<hp>/seed=S). workdir 설정 폴더 ↔ lora 폴더 = record/train/train_settings.txt 의 lora_dir.
#  wd_lora_reuse <MDIR> <새 lora 폴더> <지금 학습 설정 글>: record/train/train_settings.txt 의 lora_dir 이 있고, 경로 값만 뺀 설정이 지금과 같으면
#     그 옛 lora 폴더 (자리가 옮겨져 hash 가 바뀐 경우), 아니면 새 폴더를 출력.
# ===================================================================
WD_TOPIC="${WD_TOPIC:-physical_aware}"
WD_KEY_ORDER=(res clips steps lr rank alpha warmup lam_mode lam neg batch nneg K tau topk jT js beta sign group teacher layer ds coef margin ncand guide gstart gend gevery db G kl clip nfe)
WD_NO_TRAIN=" baseline videorepa_released baseline_authors_videos videorepa_released_authors_videos wmreward physvid vjs_guidance vjs_rank bon_base bon_wmreward bon_vjs bon_aprx_vjs_top1 bon_aprx_vjs_top2 bon_aprx_vjs_top4 bon_aprx_vjs_top8 bon_aprx_vjs_top16 bon_voe bon_pc_oracle "
[[ -n "${ROOT:-}" ]] || ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"   # shells/others/ 에서 두 칸 위 (2026-11-20)
if [[ -z "${WD_MODE:-}" ]]; then case "${FRONT_MODE:-${MODE:-}}:$0" in offline:*|:*shells/offline/*) WD_MODE=offline;; *) WD_MODE=online;; esac; fi
[[ "${WD_MODE}" == online || "${WD_MODE}" == offline ]] || { echo "[_paths] WD_MODE 는 online|offline: ${WD_MODE}" >&2; return 2 2> /dev/null || exit 2; }
if [[ "${SMOKE:-0}" == 1 ]]; then WD_EXP=exp_smoke; else WD_EXP="${WD_EXP:-exp_main}"; fi; export WD_MODE WD_EXP
[[ "${WD_EXP}" == exp_main || "${WD_EXP}" == exp_smoke ]] || { echo "[_paths] WD_EXP 는 exp_main|exp_smoke: ${WD_EXP}" >&2; return 2 2> /dev/null || exit 2; }
_wd_base() { echo "${ROOT}/workdir/${WD_MODE}/${WD_EXP}"; }
wd_prompt_name() {   # wd_prompt_name <setting> → videophy · videophy2 · phygenbench (그 밖은 묶음 이름 그대로)
  local p="${1%%_seed*}"; case "${p}" in vp2_*) echo videophy2;; pgb[0-9]*) echo phygenbench;; vp[0-9]*|vpfirst[0-9]*) echo videophy;; *) echo "${p}";; esac; }
wd_prompt_n() {   # wd_prompt_n <setting> → prompt 수 폴더: 344 · 10 · first10 · 590 · 160
  local p="${1%%_seed*}"; case "${p}" in vp2_*) echo "${p#vp2_}";; pgb[0-9]*) echo "${p#pgb}";; vp10first1) echo first1;; vpfirst[0-9]*) echo "first${p#vpfirst}";; vp[0-9]*) echo "${p#vp}";; *) echo all;; esac; }

_wd_name() {   # _wd_name <종류> <값>: 폴더 이름 하나 (영문·숫자·._+-, '/'·'..' 없음; '=' 는 종류 name·tag (data 캐시·표 tag) 에만)
  local rx='^[A-Za-z0-9][A-Za-z0-9._+-]*$'
  [[ "$1" == name || "$1" == tag ]] && rx='^[A-Za-z0-9][A-Za-z0-9._+=-]*$'
  if [[ ! "$2" =~ ${rx} || "$2" == *..* ]]; then
    echo "[_paths] $1 '$2' 는 폴더 이름 하나 (영문·숫자·._+-) 여야 함" >&2; return 2
  fi
}
wd_method() {   # wd_method <code 이름> → method 폴더 이름
  case "$1" in
    repa|videorepa) echo videorepa;; aprx_vjs_loss|aprx_vjs) echo aprx_vjs;; vjs_rw_contrastive|vjs_rw_temporal) echo vjs_rw_temporal;;
    ours_trans_loss|lpmc_trans) echo lpmc_trans;; pgml_loss|pgml) echo pgml;; pgml_trans_loss|pgml_trans) echo pgml_trans;;
    wmreward_bon|wmreward) echo wmreward;; CogVideoX-5B|baseline) echo baseline;; VideoREPA-5B_released|videorepa_released) echo videorepa_released;;
    CogVideoX-5B_authors_videos|baseline_authors_videos) echo baseline_authors_videos;;
    VideoREPA-5B_released_authors_videos|videorepa_released_authors_videos) echo videorepa_released_authors_videos;;
    base|vjs_rw|vjs_draft|vjs_infonce|vjs_infonce_temporal|physvid|vjs_guidance) echo "$1";;
    vjs_rank|bon_base|bon_wmreward|bon_vjs|bon_voe|bon_pc_oracle) echo "$1";;   # bon_voe: 2026-11-29 VoE surprise BoN arm
    bon_aprx_vjs_top1|bon_aprx_vjs_top2|bon_aprx_vjs_top4|bon_aprx_vjs_top8|bon_aprx_vjs_top16) echo "$1";;   # 2026-11-25 B24 근사 top-k VJS arm (261201 TODO)   # 2026-11-19 B20·B21 (vjs_rank = 바탕 모델 seed 묶음의 VJS 순위), B24 (같은 후보 묶음의 Best-of-N: base = 후보 0, wmreward, vjs)
    vjs_triplet_dpo|vjs_triplet_dpo_random|vjs_triplet_grpo|vjs_triplet_grpo_offline|vjs_triplet_grpo_offline_random) echo "$1";;   # 2026-11-24 VJS triplet 선호 학습 (Flow-DPO·무작위 짝 대조·Flow-GRPO)
    *) echo "[_paths] 모르는 method/code 이름 '$1'" >&2; return 2;;
  esac
}
_wd_lam_default() { case "$1" in aprx_vjs|vjs_infonce|vjs_infonce_temporal) echo gradnorm;; pgml|pgml_trans|lpmc_trans) echo sched;; esac; }
wd_levels() {   # wd_levels <method> k=v …  → k=v/k=v/…/seed=S (KEY_ORDER 순)
  local m="$1"; shift
  local -A kv=(); local x k v out="" lam_def
  for x in "$@"; do
    [[ "${x}" == *=* ]] || { echo "[_paths] 설정은 k=v 꼴: '${x}'" >&2; return 2; }
    k="${x%%=*}"; v="${x#*=}"
    [[ -n "${v}" ]] || { echo "[_paths] 설정 '${k}' 의 값이 비었음" >&2; return 2; }
    [[ -z "${kv[${k}]+x}" ]] || { echo "[_paths] 설정 '${k}' 가 두 번" >&2; return 2; }
    if [[ "${k}" != seed && " ${WD_KEY_ORDER[*]} " != *" ${k} "* ]]; then echo "[_paths] 모르는 설정 key '${k}' (_paths.sh 머리말의 순서표)" >&2; return 2; fi
    _wd_name "${k}" "${v#-}" || return 2   # 값은 음수 부호 허용 (sign=-1)
    kv[${k}]="${v}"
  done
  lam_def="$(_wd_lam_default "${m}")"
  [[ -n "${kv[lam_mode]+x}" && "${kv[lam_mode]}" == "${lam_def}" ]] && unset 'kv[lam_mode]'
  for k in "${WD_KEY_ORDER[@]}"; do [[ -n "${kv[${k}]+x}" ]] && out+="${k}=${kv[${k}]}/"; done
  if [[ -n "${kv[seed]+x}" ]]; then out+="seed=${kv[seed]}/"
  elif [[ "${WD_NO_TRAIN}" != *" ${m} "* ]]; then echo "[_paths] 학습 method '${m}' 는 seed 가 있어야 함" >&2; return 2; fi
  echo "${out%/}"
}
wd_method_dir() {   # wd_method_dir <ckpt> <method|code 이름> [k=v …] → workdir/<ckpt>/<method>/<k=v>/…
  local ckpt="$1" m lv; shift
  _wd_name ckpt "${ckpt}" || return 2
  m="$(wd_method "$1")" || return 2; shift
  lv="$(wd_levels "${m}" "$@")" || return 2
  echo "$(_wd_base)/${ckpt}/${m}${lv:+/${lv}}"
}
wd_setting() {   # wd_setting <prompt 묶음> <seed> [seed 수 (기본 1)] [HxWxT]
  local s="$1_seed$2"; (( ${3:-1} > 1 )) && s+="x$3"; [[ -n "${4:-}" ]] && s+="_$4"
  _wd_name setting "${s}" || return 2; echo "${s}"
}
wd_results()      { _wd_name setting "$2" && echo "$1/results/$(wd_prompt_name "$2")"; }
wd_eval()         { _wd_name bench "$2" && _wd_name setting "$3" && echo "$1/eval/${WD_TOPIC}/$2/$(wd_prompt_n "$3")"; }
wd_record()       { _wd_name setting "$2" && echo "$1/record/$(wd_prompt_name "$2")/$(wd_prompt_n "$2")"; }
wd_guard_generation() {   # wd_guard_generation <MDIR> <setting>: 같은 results/<prompt_name> 에 seed·해상도·step 이 다른 영상을 섞지 않음
  local f="$1/record/$(wd_prompt_name "$2")/generation.txt" g="${2#*_seed}"
  if [[ -f "${f}" && "$(< "${f}")" != "${g}" ]]; then echo "[_paths] ${f#"${ROOT}"/}: 이미 ${f##*/} = $(< "${f}") 로 만든 영상이 있음, 지금 ${g} (섞지 않고 멈춤)" >&2; return 2; fi
  [[ "${DRY_RUN:-0}" == 1 || -f "${f}" ]] || { mkdir -p "$(dirname "${f}")" && printf '%s\n' "${g}" > "${f}.tmp.$$" && mv "${f}.tmp.$$" "${f}"; }
}
wd_train_record() { echo "$1/record/train"; }
wd_train_eval()   { echo "$1/eval/train"; }
wd_table() {   # wd_table <ckpt> <bench> <setting> <ID> [tag]
  _wd_name ckpt "$1" && _wd_name bench "$2" && _wd_name setting "$3" && _wd_name ID "$4" || return 2
  [[ -z "${5:-}" ]] || _wd_name tag "$5" || return 2
  echo "$(_wd_base)/$1/_tables/${WD_TOPIC}/$2/$3/$4${5:+/$5}"
}
wd_run()      { _wd_name ckpt "$1" && _wd_name ID "$2" && echo "$(_wd_base)/$1/_runs/${WD_TOPIC}/$2"; }
wd_bench_n() {   # wd_bench_n <VideoPhy prompt 묶음> → "<VideoPhy-2 prompt 수> <PhyGenBench prompt 수>" (bench_all.sh·_make_table.sh 공통)
  local n; case "$1" in vp344) echo "590 160";; vp10first1) echo "1 1";; vpfirst[1-9]*) n="${1#vpfirst}"; echo "$(( n < 590 ? n : 590 )) $(( n < 160 ? n : 160 ))";; *) echo "10 10";; esac; }
wd_data()     { _wd_name ckpt "$1" && _wd_name kind "$2" && _wd_name name "$3" && echo "$(_wd_base)/$1/_data/${WD_TOPIC}/$2/$3"; }
wd_latent_dir() {   # wd_latent_dir <ckpt> <이름>: 학습 latent 캐시 = workdir/<mode>/<exp>/<ckpt>/_data/physical_aware/latents/<이름>.
  # 옛 자리 datasets/physical_aware/aux_latents/ 는 쓰지 않음 (aux_data 가 그 manifest 를 다른 실험 목록으로 덮어쓸 수 있어서; Codex r1 2026-11-19)
  _wd_name ckpt "$1" && _wd_name name "$2" || return 2
  wd_data "$1" latents "$2"
}
wd_analysis() { _wd_name ID "$1" && echo "${ROOT}/workdir/_analysis/${WD_TOPIC}/$1"; }
wd_set_dirs() {   # wd_set_dirs <MDIR> <setting>: RESULTS_DIR EVAL_VP_DIR EVAL_VP2_DIR RECORD_DIR TRAIN_RECORD_DIR TRAIN_EVAL_DIR 를 정함 (생성 조건이 다르면 멈춤)
  _wd_name setting "$2" || return 2
  wd_guard_generation "$1" "$2" || return 2
  RESULTS_DIR="$(wd_results "$1" "$2")" && EVAL_VP_DIR="$(wd_eval "$1" videophy "$2")" && EVAL_VP2_DIR="$(wd_eval "$1" videophy2 "$2")" \
    && RECORD_DIR="$(wd_record "$1" "$2")" && TRAIN_RECORD_DIR="$(wd_train_record "$1")" && TRAIN_EVAL_DIR="$(wd_train_eval "$1")"
}
wd_norm_settings() {   # 학습 설정 글에서 lora_dir 줄과 workdir 안 경로 값을 지움 (결과 자리만 옮겨진 같은 설정을 같게 봄)
 sed -E -e '/^lora_dir=/d' -e 's#(^|[= ])([^ =]*/)?workdir/[^ ]*#\1<workdir>#g'; }   # workdir 안 경로만 지움 (ckpt·datasets 경로는 입력 식별자라 비교함; Codex r1)
wd_lora_reuse() {   # wd_lora_reuse <MDIR> <새 lora 폴더> <지금 학습 설정 글>
  local f; f="$(wd_train_record "$1")/train_settings.txt"
  if [[ -f "${f}" ]]; then
    local old; old="$(sed -n 's/^lora_dir=//p' "${f}" | tail -1)"
    if [[ -n "${old}" && "${old}" != "$2" ]] && [[ "$(wd_norm_settings < "${f}")" == "$(printf '%s\n' "$3" | wd_norm_settings)" ]]; then
      echo "${old}"; return 0
    fi
  fi
  echo "$2"
}
wd_shell() {   # wd_shell <상대 경로>: shells/<p> 또는 shells/others/<p> (2026-11-18 shells/{check,common,exp_main} → shells/others/ 옮김 중) 중 있는 것
  local p="$1" c
  for c in "${ROOT}/shells/others/${p}" "${ROOT}/shells/others/${p#common/}" "${ROOT}/shells/${p}"; do [[ -f "${c}" ]] && { echo "${c}"; return 0; }; done
  echo "[_paths] shell 없음: shells/${p} (shells/others/ 도 봄)" >&2; return 2
}
_wd_norm_settings() { wd_norm_settings "$@"; }   # 옛 이름 (B14.sh 가 씀)
# 공식 third-party repo 자리 (2026-11-27; python 쪽 = utils_local/common/baselines.py, 같은 순서; repo 마다 따로):
#   baseline_dir <repo> [하위 경로] → BASELINES_ROOT/<repo> (env 가 있으면 그대로; 상대 경로는 ROOT 기준) > ROOT/baselines/<repo> > ROOT/../baselines/<repo>
#                                    > ROOT/utils_local/third_party/<repo> (옛 자리; 아무 데도 없으면 이 경로)
#   baseline_canon (stdin → stdout): 글 안의 실제 repo 경로를 옛 꼴 utils_local/third_party/<repo> 로 (지문·조건 글이 repo 자리와 무관하게)
BASELINE_REPOS=(VideoREPA PhysVid PhyGenBench WMReward)
baseline_dir() {
  local repo="${1:-}" br c
  [[ "${repo}" =~ ^[A-Za-z0-9][A-Za-z0-9._-]*$ && "${repo}" != *..* ]] || { echo "[_paths] baseline repo 이름은 폴더 하나: '${repo}'" >&2; return 2; }
  shift
  if [[ -n "${BASELINES_ROOT:-}" ]]; then
    br="${BASELINES_ROOT}"; [[ "${br}" == /* ]] || br="${ROOT}/${br}"
    br="$(realpath -m -s -- "${br}")" || return 2; c="${br%/}/${repo}"   # python os.path.normpath 와 같은 글 (symlink 는 풀지 않음)
  else
    for c in "${ROOT}/baselines/${repo}" "$(dirname "${ROOT}")/baselines/${repo}" "${ROOT}/utils_local/third_party/${repo}"; do [[ -d "${c}" ]] && break; done
  fi
  echo "${c}${1:+/$1}"
}
# 실행 환경 폴더 (Dockerfile·ddiff tar·IMAGE.json; 2026-11-27 ROOT 옆 vd_jepa/env 로 옮김): env_dir [하위 경로]
#   ENV_ROOT (env 가 있으면 그대로; 상대 경로는 ROOT 기준) > ROOT/env > ROOT/../env (아무 데도 없으면 ROOT/../env). python 쪽 = utils_local/common/baselines.py env_dir
env_dir() {
  local c
  if [[ -n "${ENV_ROOT:-}" ]]; then c="${ENV_ROOT}"; [[ "${c}" == /* ]] || c="${ROOT}/${c}"; c="$(realpath -m -s -- "${c}")" || return 2
  else
    for c in "${ROOT}/env" "$(dirname "${ROOT}")/env"; do [[ -d "${c}" ]] && break; done
  fi
  echo "${c}${1:+/$1}"
}
baseline_canon() {   # 글자 그대로 바꿈 (정규식 아님); 경로 뒤가 '/'·끝·영문숫자._- 밖의 글자일 때만 (VideoREPA_x 같은 이웃 폴더는 그대로)
  local r d pairs=""
  for r in "${BASELINE_REPOS[@]}"; do d="$(baseline_dir "${r}")" || return 2; pairs+="${d}"$'\n'"utils_local/third_party/${r}"$'\n'; done
  _BLC="${pairs}" awk 'BEGIN { n = split(ENVIRON["_BLC"], a, "\n") - 1 }
    { out = ""; s = $0
      while (s != "") { best = 0; bl = 0
        for (i = 1; i < n; i += 2) { p = index(s, a[i]); if (p > 0 && (best == 0 || p < best || (p == best && length(a[i]) > bl))) {
            nx = substr(s, p + length(a[i]), 1); if (nx == "" || nx !~ /[A-Za-z0-9._-]/) { best = p; bl = length(a[i]); bi = i } } }
        if (best == 0) { out = out s; break }
        out = out substr(s, 1, best - 1) a[bi + 1]; s = substr(s, best + bl) }
      print out }'
}
