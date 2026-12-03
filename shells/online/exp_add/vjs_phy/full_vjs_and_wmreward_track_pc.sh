#!/bin/bash
# full VJS 와 WMReward 가 물리 타당성 (VideoPhy PC) 을 대표하는가 — 기존 metric 과의 상관 (GT [보조 실험], 노션 B20·B21)
# =====================================================================================================
# 실험 목표: 후보 proxy 가 physical plausibility 를 대표하는지 안다.
# 후보:     full VJS (정확 VJS), WMReward reward (= −surprise; scorer ViT-L (논문 ViT-g))
# 방법:     prompt 마다 seed 여럿으로 Wan2.2-TI2V-5B 생성 —> 영상마다 full VJS · WMReward · VideoPhy PC 짝 DB —> proxy 마다 prompt 안 상위·하위 (thre)
#           선별 —> proxy 마다 VideoPhy PC 와의 상관 (상위 − 하위 PC 차·seed 묶음 순열 p, prompt 안 Spearman ρ 평균·순열 p)
# 설정:     online = 작은 시험: VideoPhy prompt 앞 2 개 × seed 8, 256×448×17, NFE 20; 상위·하위 2 개 (thre 0.25, 판정 안 함)
# 결과:     표 eval/physical_aware/proxy_pc/<N>/proxy_pc.{csv,json} (행 = proxy {full_vjs, wmreward}, 열 = 상위 PC · 하위 PC · 차 · p · ρ · p)
#           + VJS 대 PC·SA·VideoPhy-2·WMReward 상관 eval/physical_aware/vjs_corr/<N>/b21_corr.* (workdir/online/exp_main/Wan2.2-TI2V-5B-Diffusers/vjs_rank/)
# 단계:     1) _gen_rank_stage.sh (생성 → full VJS → 순위)  2) _rank_corr_stage.sh (VideoPhy·VideoPhy-2 → WMReward → 상관 → proxy 표)
#           두 단계는 같은 B20_* 값을 씀 (각 단계 머리말). 끝난 영상·점수는 각 단계의 resume 으로 건너뜀.
# Run:      bash shells/online/exp_add/vjs_phy/full_vjs_and_wmreward_track_pc.sh    Dry-run: DRY_RUN=1 …    Detach: DETACH=1 … (끊기면 같은 명령)
# =====================================================================================================
set -o pipefail
D="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd -P)"
source "${D}/../../../others/_common.sh"
if [[ "${DETACH:-0}" == 1 && "${DRY_RUN:-0}" != 1 ]]; then   # 두 단계를 차례로 한 process 에서 (각 단계의 DETACH 는 끔)
  export WD_MODE=online; source "${ROOT}/shells/others/_paths.sh"; L="$(wd_run Wan2.2-TI2V-5B-Diffusers full_vjs_and_wmreward_track_pc)/record/log/full_vjs_and_wmreward_track_pc.log" || exit 2
  detach_if_requested full_vjs_and_wmreward_track_pc "${L}" "$@"
fi
export DETACH=0 WD_MODE=online   # Codex r1: 자리와 상관없이 online workdir
bash "${D}/_gen_rank_stage.sh" "$@" || exit $?
bash "${D}/_rank_corr_stage.sh" "$@"
