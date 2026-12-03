#!/bin/bash
# full VJS 와 WMReward 가 물리 타당성 (VideoPhy PC) 을 대표하는가 — online A6000 에서 offline 본 config (GT [보조 실험], 노션 B20·B21)
# =====================================================================================================
# 실험 목표: 후보 proxy 가 physical plausibility 를 대표하는지 안다 (full_vjs_and_wmreward_track_pc.sh 와 같은 실험, 값만 offline 본 config).
# 후보:     full VJS (정확 VJS), WMReward reward (= −surprise; scorer ViT-L (논문 ViT-g))
# 방법:     prompt 마다 seed 여럿으로 Wan2.2-TI2V-5B 생성 —> 영상마다 full VJS · WMReward · VideoPhy PC 짝 DB —> proxy 마다 prompt 안 상위·하위 (thre)
#           선별 —> proxy 마다 VideoPhy PC 와의 상관 (상위 − 하위 PC 차·seed 묶음 순열 p, prompt 안 Spearman ρ 평균·순열 p)
# 설정:     offline 과 같은 본 config: vp10 prompt × seed 100, 480×832×97, NFE 50, VJS T16 s6; 상위·하위 10 개 (thre 0.1), 순열 10000.
#           A6000 48 GB 에 맞춰 batch 만 줄임 (생성 1, VJS 2, VideoPhy 4; 결과 값은 batch 와 무관). online 몸통은 판정 안 함 (B21_JUDGE=0) → 표를 보고 판단.
# 결과:     workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/{results,eval,record} 의 vp10 setting 폴더 (작은 시험 first2 와 섞이지 않음)
#           표 eval/physical_aware/proxy_pc/10/proxy_pc.{csv,json}, eval/physical_aware/vjs_corr/10/b21_corr.*
# 단계:     1) _gen_rank_stage_fullcfg.sh (생성 → full VJS → 순위)  2) _rank_corr_stage_fullcfg.sh (VideoPhy·VideoPhy-2 → WMReward → 상관 → proxy 표)
# Run:      GPU=2 bash shells/online/exp_add/vjs_phy/full_vjs_and_wmreward_track_pc_fullcfg.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 … (끊기면 같은 명령)
# Env:      A6000 48 GB (aigpu07102), conda env vd. 추정 (실측 아님): 생성 1,000 × 2–4 분 ≈ 35–65 h, VJS T16 1,000 × 1–3 분 ≈ 17–50 h → GPU 1 장 2–5 일.
# =====================================================================================================
set -o pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${D}/../../../others/_common.sh"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then   # 두 단계를 차례로 한 process 에서 (각 단계의 DETACH 는 끔)
  export WD_MODE=online; source "${ROOT}/shells/others/_paths.sh"; L="$(wd_run Wan2.2-TI2V-5B-Diffusers full_vjs_and_wmreward_track_pc_fullcfg)/record/log/full_vjs_and_wmreward_track_pc_fullcfg.log" || exit 2
  detach_if_requested full_vjs_and_wmreward_track_pc_fullcfg "${L}" "$@"
fi
export DETACH=0 WD_MODE=online
bash "${D}/_gen_rank_stage_fullcfg.sh" "$@" || exit $?
bash "${D}/_rank_corr_stage_fullcfg.sh" "$@"
